"""Estimate which supplied descriptor coordinates survive a change of viewpoint."""
import json

import numpy as np
import pandas as pd

from anchor_portfolio_forecasts import REFERENCE as CHALLENGER
from catalog_counterfactual import SECONDARY
from collaborative_ranker import SIGNALS, evidence, run
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN
from latest_portfolio_forecasts import CACHE as BASE, REFERENCE, prepare
from pair_density_audit import pair_examples
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'descriptor_reliability_cache'
CHANNELS = (1, 2, 3, 4)


def variation(vectors, left, right, weights):
    total = np.zeros(vectors.shape[1], dtype=np.float64)
    for start in range(0, len(left), 2048):
        take = slice(start, start + 2048)
        delta = vectors[left[take]] - vectors[right[take]]
        total += weights[take] @ np.square(delta)
    return total / weights.sum()


def summarize(g, q, labels, gv, qv):
    a, b, c, d = pair_examples(normalize(g), labels, gv)
    size = np.bincount(labels)
    positive_weight = (1. / np.sqrt(size[labels[a]])).astype(np.float32)
    negative_weight = (1. / np.sqrt(size[labels[c]])).astype(np.float32)
    positive_cross, negative_cross = gv[a] != gv[b], gv[c] != gv[d]
    channels = []
    strength = []
    for raw in (True, False):
        if raw:
            center = np.median(g, axis=0)
            scale = np.maximum(np.median(np.abs(g - center), axis=0), .40)
            z, u = (g - center) / scale, (q - center) / scale
        else:
            z, u = np.tanh((g - center) / (1.9 * scale)), np.tanh((q - center) / (1.9 * scale))
        z, u = z.clip(-5., 5.), u.clip(-5., 5.)
        null = variation(z, c, d, negative_weight)
        results = []
        for crossing in (False, True):
            wp = positive_weight * np.where(positive_cross | (not crossing), 1., .12)
            wn = negative_weight * np.where(negative_cross | (not crossing), 1., .25)
            same = variation(z, a, b, wp.astype(np.float32))
            different = variation(z, c, d, wn.astype(np.float32))
            stabilizer = .27 * np.median(null)
            ratio = np.log((different + stabilizer) / (same + stabilizer))
            weights = np.exp(2.2 * (ratio - np.median(ratio))).clip(.20, 4.).astype(np.float32)
            results.append(normalize(u * weights) @ normalize(z * weights).T)
            strength.append(ratio)
        if raw:
            unweighted = normalize(u) @ normalize(z).T
        channels.extend(results)
    same = qv[:, None] == gv
    mixed = np.where(same, channels[2], channels[3])
    mixed = .45 * mixed + .30 * channels[1] + .25 * unweighted
    return (unweighted, *channels, mixed), np.stack(strength)


def retrieve(train, frame, x, species, seed):
    path = CACHE / f'{species}_{seed}.npz'
    gidx, qidx = catalog_split(train, frame, species, seed)
    if path.exists():
        result = read(path)
        assert np.array_equal(result['query'], qidx)
        return result
    names, labels = np.unique(frame.iloc[gidx].identity.to_numpy(), return_inverse=True)
    view = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    gv, qv = view[gidx], view[qidx]
    order = np.argsort(labels, kind='stable')
    first = np.r_[0, np.bincount(labels).cumsum()[:-1]]
    matrices, ratios = summarize(x[gidx], x[qidx], labels, gv, qv)
    values = [np.maximum.reduceat(m[:, order], first, axis=1) for m in matrices]
    observed = np.maximum.reduceat((qv[:, None] == gv)[:, order], first, axis=1)
    result = {'query': qidx, 'names': names.astype(str), 'X': np.stack(values, axis=2),
              'observed': observed, 'ratios': ratios}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **result)
    return result


def official_audit(train, test, frame, x):
    original = pd.read_csv(ROOT / REFERENCE)
    updated = pd.read_csv(ROOT / CHALLENGER)
    verify_submission(original, test, train)
    verify_submission(updated, test, train)
    official = {s: retrieve(train, frame, x, s, 'test') for s in SPLITS}
    counts = {}
    for species, features in official.items():
        rows = features['query']
        ids = frame.iloc[rows].id
        case, prior, novelty, z, seen, names = evidence(species, 'test', features, BASE)
        expect = original.set_index('id').loc[ids, 'predictions'].tolist()
        assert expect == [' '.join(row) for row in case.before]
        changed = np.asarray(updated.set_index('id').loc[ids, 'predictions'].str.split().tolist())
        open_first = case.before[:, 0] == UNKNOWN
        first_known = case.before[np.arange(len(rows)), open_first.astype(int)]
        rival = np.searchsorted(names, first_known)
        assert np.array_equal(names[rival], first_known)
        suitable_view = seen[np.arange(len(rows)), rival]
        expert = z[:, :, CHANNELS].mean(axis=2)
        alternatives = names[expert.argmax(axis=1)]
        votes = (z.argmax(axis=1) == rival[:, None])[:, CHANNELS].sum(axis=1)
        ambiguity = np.abs(prior[np.arange(len(rows)), rival] * (1. - novelty) - novelty) < .15
        groups = {'novelty_first': open_first, 'known_first': ~open_first,
                  'novelty_first_no_view_for_known_rival': open_first & ~suitable_view,
                  'novelty_first_with_no_view_and_retrieval_agreement': open_first & ~suitable_view & (votes >= 3),
                  'known_identity_disagreement': alternatives != first_known,
                  'close_known_vs_novelty_posterior': ambiguity,
                  'view_anchor_changed_first': case.before[:, 0] != changed[:, 0]}
        local = read(BASE / f'{species}_{TEST_LIKE_SEED}.npz')
        scored = retrieve(train, frame, x, species, TEST_LIKE_SEED)
        assert np.array_equal(local['query'], scored['query'])
        ltruth = local['target']
        lnovel = local['before'][:, 0] == UNKNOWN
        lrival = local['before'][np.arange(len(ltruth)), lnovel.astype(int)]
        lc = np.searchsorted(scored['names'], lrival)
        lseen = scored['observed'][np.arange(len(ltruth)), lc]
        scopes = {'novelty_first': lnovel, 'known_first': ~lnovel,
                  'novelty_first_no_view_for_known_rival': lnovel & ~lseen}
        credit = 1. / np.arange(1, 6)
        actual = (local['before'] == ltruth[:, None]) @ credit
        # Preserve every known identity's relative order and give up to one
        # chance to move new_individual up or out. This is a labeled diagnostic.
        known_rank = ((local['before'] == ltruth[:, None]) &
                      (ltruth[:, None] != UNKNOWN)) @ credit
        positions = np.argmax(local['before'] == UNKNOWN, axis=1)
        true_positions = np.argmax(local['before'] == ltruth[:, None], axis=1)
        improves = (known_rank > 0) & (local['before'] == UNKNOWN).any(axis=1) & (positions < true_positions)
        fixed = actual.copy()
        fixed[improves] = 1. / true_positions[improves]
        fixed[ltruth == UNKNOWN] = 1.
        q = features['ratios']
        stable = np.corrcoef(q[0], q[1])[0, 1]
        counts[species] = {
            'official_rows': len(rows),
            'unlabeled_counts': {name: int(mask.sum()) for name, mask in groups.items()},
            'test_like_validation': {name: {'rows': int(mask.sum()),
                'rank1_error_rate': float((local['before'][mask, 0] != ltruth[mask]).mean()),
                'known_rival_is_truth': int(np.sum(mask & (lrival == ltruth)))}
                for name, mask in scopes.items() if mask.any()},
            'test_like_novelty_oracle_with_current_known_candidates': {
                'baseline_map5': float(actual.mean()), 'oracle_map5': float(fixed.mean())},
            'descriptor_reliability_correlation_all_vs_cross_view': float(stable),
            'descriptor_reliability_top_quartile_overlap': int(len(np.intersect1d(
                np.argsort(q[0])[-len(q[0]) // 4:], np.argsort(q[1])[-len(q[1]) // 4:]))),
        }
    (ROOT / 'official_test_feature_audit.json').write_text(json.dumps(
        {'reference': REFERENCE, 'official_test_labels_used': False, 'species': counts}, indent=2) + '\n')
    print('Audited', sum(v['official_rows'] for v in counts.values()), 'official test rows', flush=True)


if __name__ == '__main__':
    train, test, frame, x = load()
    prepare(train, frame, x)
    official_audit(train, test, frame, x)
    SIGNALS['descriptor_reliability'] = (retrieve, CHANNELS)
    for species, dev in SPLITS.items():
        seeds = (*dev, TEST_LIKE_SEED, SECONDARY[species])
        run(train, test, frame, x, species, seeds, 'descriptor_reliability', archive=BASE, reference=REFERENCE)
