"""Pair a fixed model's ranked OOF predictions with both submitted architectures.

Input can be an NPZ, a CSV, a DataFrame, or a mapping. Supply five animal names
in `predictions` (matrix or space-separated strings) with an episode query key
`qi`, or species + split + image ID or training row index. Multiple inputs can
cover disjoint sets of rows, but the union must cover every query for each
represented species. Other species inherit their ranks from the chosen anchor.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v4_paired_evaluation import CHECKS, as_archive, check_reference, evaluate, validate_order
from wildlife import DATA, ROOT


V3 = ROOT / 'v5_reference_v3.npz'
TAIL = ROOT / 'v5_reference_tail.npz'
SUBMISSIONS = {'v3': 'submission_v3_hyena_confidence.csv', 'tail': 'submission_v4_leopard_tail.csv'}


def load_part(value):
    if isinstance(value, (str, Path)) and Path(value).suffix == '.csv':
        value = pd.read_csv(value, dtype=str, keep_default_na=False)
    if isinstance(value, pd.DataFrame):
        return {c: value[c].to_numpy() for c in value}
    return as_archive(value)


def ranking_matrix(values):
    values = np.asarray(values)
    if values.ndim == 1:
        values = np.asarray([row.split() if isinstance(row, (str, np.str_)) else row for row in values])
    if values.ndim != 2 or values.shape[1] != 5 or values.dtype.kind not in 'OU':
        raise ValueError('Expected five species-valid animal labels per OOF row.')
    return values.astype(str)


def reference_frame(ref):
    return pd.DataFrame({k: ref[k] for k in ('qi', 'sp', 'split', 'qid', 'qidx', 'identity', 'truth')})


def resolve_rows(frame, part):
    aliases = {'species': 'sp', 'seed': 'split', 'id': 'qid', 'query': 'qidx', 'groups': 'identity'}
    data = {k: np.asarray(v) for k, v in part.items() if k != 'predictions'}
    for alias, field in aliases.items():
        if alias in data and field not in data:
            data[field] = data[alias]
    if 'qi' in data:
        keys = pd.Index(frame.qi)
        row = keys.get_indexer(data['qi'].astype(str))
    else:
        id_col = 'qid' if 'qid' in data else 'qidx'
        columns = ['sp', 'split', id_col]
        if not set(columns).issubset(data):
            raise ValueError('OOF keys require qi, or species, split and qid/qidx. Test IDs alone have no truth.')
        keys = pd.MultiIndex.from_frame(frame[columns].astype(str))
        provided = pd.MultiIndex.from_arrays([data[k].astype(str) for k in columns])
        row = keys.get_indexer(provided)
    if np.any(row < 0) or len(np.unique(row)) != len(row):
        raise ValueError('Unknown or repeated episode query in model rankings.')
    aligned = frame.iloc[row]
    for col in frame:
        if col in data and not np.array_equal(aligned[col].to_numpy(str), data[col].astype(str)):
            raise ValueError(f'OOF metadata mismatch for {col}.')
    return row


def overlay(ref, parts):
    frame = reference_frame(ref)
    pieces, positions = [], []
    for item in parts:
        part = load_part(item)
        row = resolve_rows(frame, part)
        ranking = ranking_matrix(part['predictions'])
        if len(ranking) != len(row):
            raise ValueError('Predictions and episode keys have different lengths.')
        positions.append(row)
        pieces.append(ranking)
    if not positions:
        raise ValueError('Supply at least one keyed set of rankings.')
    chosen = np.concatenate(positions)
    if not chosen.size or len(np.unique(chosen)) != len(chosen):
        raise ValueError('Model inputs contain no rows or overlap on an episode query.')
    species = set(frame.sp.iloc[chosen])
    if not np.array_equal(np.sort(chosen), np.flatnonzero(frame.sp.isin(species))):
        raise ValueError('Rankings must cover every historical query in each supplied species.')
    base = ref['predictions']
    width = max(base.astype(str).dtype.itemsize, *(p.dtype.itemsize for p in pieces)) // 4
    out = base.astype(f'U{width}', copy=True)
    out[chosen] = np.vstack(pieces)
    validate_order(ref, out)
    return out


def reference_archives():
    v3 = as_archive(V3)
    check_reference(v3)
    return {'v3': v3, 'tail': dict(v3, predictions=overlay(v3, [TAIL]))}


def top1_counts(report, ref, candidate):
    sp, split = ref['sp'], ref['split']
    before = ref['predictions'][:, 0]
    after = candidate[:, 0]
    truth = ref['truth']
    win = (before != truth) & (after == truth)
    loss = (before == truth) & (after != truth)
    both_wrong = (before != after) & (before != truth) & (after != truth)

    def add(summary, mask):
        summary.update(top1_wins=int(win[mask].sum()), top1_losses=int(loss[mask].sum()),
                       top1_changed_both_wrong=int(both_wrong[mask].sum()))
        assert summary['top1_changed'] == summary['top1_wins'] + summary['top1_losses'] + summary['top1_changed_both_wrong']

    for key in ('pooled_test_weighted', 'pooled_test_weighted_by_rows', 'pooled_equal_species'):
        add(report[key], np.ones(len(sp), bool))
    for name, s in report['species'].items():
        add(s, sp == name)
    for (species, seed) in set(zip(sp, split)):
        add(report['per_split'][f'{species}_{seed}'], (sp == species) & (split == seed))
    for name, mapping in CHECKS.items():
        masks = [(sp == species) & (split == seed) for species, seed in mapping.items()]
        add(report['historical_checks'][name], np.logical_or.reduce(masks))


def compare_predictions(artifact, *more, anchor='v3', draws=4000):
    """Apply species-complete keyed overrides once and compare that candidate against V3 and tail."""
    refs = reference_archives()
    if anchor not in refs:
        raise ValueError(f'Unknown anchor {anchor!r}')
    proposed = overlay(refs[anchor], (artifact, *more))
    reports = {}
    for name, ref in refs.items():
        report = evaluate(ref, proposed, draws=draws)
        top1_counts(report, ref, proposed)
        reports[name] = report
    return {'anchor': anchor, 'comparisons': reports}


def official_differences(path, data_dir=DATA / 'reid_student_data_main'):
    """Validate the official CSV and count disagreements; hidden labels are unavailable."""
    test = pd.read_csv(data_dir / 'test.csv', dtype=str)
    train = pd.read_csv(data_dir / 'train.csv', dtype=str)
    def checked(candidate):
        sub = pd.read_csv(candidate, dtype=str, keep_default_na=False)
        if list(sub.columns) != ['id', 'predictions'] or not sub.id.equals(test.id):
            raise ValueError(f'CSV schema or test order differs for {candidate}')
        ranks = ranking_matrix(sub.predictions.to_numpy())
        if np.any(np.sort(ranks, axis=1)[:, 1:] == np.sort(ranks, axis=1)[:, :-1]):
            raise ValueError(f'Repeated identity for {candidate}')
        for species in test.species.unique():
            catalog = [*train.identity[train.species.eq(species)].unique(), 'new_individual']
            if not np.isin(ranks[test.species.eq(species)], catalog).all():
                raise ValueError(f'Invalid identity for {species} in {candidate}')
        return ranks
    proposed = checked(path)
    out = {}
    for key, name in SUBMISSIONS.items():
        old = checked(ROOT / name)
        out[key] = {}
        for sp in test.species.unique():
            use = test.species.eq(sp).to_numpy()
            different = old[use] != proposed[use]
            out[key][sp] = {'rows': int(use.sum()), 'changed_rows': int(different.any(axis=1).sum()),
                            'changes_per_rank': different.sum(axis=0).tolist(),
                            'novelty_placement_changed': int(np.any((old[use] == 'new_individual') !=
                                                                    (proposed[use] == 'new_individual'), axis=1).sum())}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', nargs='+', type=Path)
    parser.add_argument('--anchor', choices=('v3', 'tail'), default='v3')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--official', type=Path)
    args = parser.parse_args()
    result = compare_predictions(*args.predictions, anchor=args.anchor)
    if args.official:
        result['official_disagreements'] = official_differences(args.official)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: r['pooled_test_weighted'] for k, r in result['comparisons'].items()}))


if __name__ == '__main__':
    main()
