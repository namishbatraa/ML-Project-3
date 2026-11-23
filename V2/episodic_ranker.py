"""Fit complementary retrieval and novelty specialists on simulated galleries."""
import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from episodic_gallery import EPISODES, FOLDER
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import TEST_LIKE_SEED
from improve_v3 import SEEDS
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN, novelty_fitting, score
from listwise_mlp import CandidateMLP, FeatureScale
from multi_retrieval import CACHE, HARD_SEEDS
from pose_rank_pipeline import combine, read, verify_submission
from query_link_arbitration import PUBLISHED, run_species as query_link_reference
from retrieval_refinement import SPLITS, insert_novel, novelty_features, prepare
from sift_query_links import catalog_split
from verify_query_rank import blocks, probability_consensus
from wildlife import ROOT, load


SOURCE = 'submission_query_link_arbitration.csv'
POLICIES = ((0., 0., .90), *((w, 0., cutoff) for w in (.16, .32, .52) for cutoff in (.78, .94)),
            *((0., w, cutoff) for w in (.20, .42, .60) for cutoff in (.78, .94)),
            *((w, z, cutoff) for w in (.20, .36) for z in (.20, .42) for cutoff in (.78, .94)))


@dataclass
class Dataset:
    candidates: dict
    candidate_weight: np.ndarray
    novelty: dict
    novelty_weight: np.ndarray


def assemble(species, target_domain):
    old = [seed for seed, _ in SEEDS] + list(HARD_SEEDS)
    if species == 'leopard':
        old += [7811, 7192]
    cases = []
    known_weights = []
    open_parts = []
    open_weights = []
    for seed in (*old, *EPISODES):
        case = read(CACHE / f'{species}_{seed}.npz')
        spans = blocks(case)
        weight = sample_importance(domain_columns(case), target_domain)
        weight *= 1.65 if seed in EPISODES else .66
        candidate_weights = np.repeat(weight, np.diff(spans))
        known = case['names'] != UNKNOWN
        hit = np.add.reduceat(case['y'] & known, spans[:-1]).astype(bool)
        use = known & np.repeat(hit, np.diff(spans))
        cases.append({name: value[use] for name, value in case.items()
                      if name in ('X', 'query', 'groups', 'names', 'y')})
        known_weights.append(candidate_weights[use])
        open_parts.append(novelty_features(case))
        open_weights.append(weight)
    return Dataset(combine(cases), np.concatenate(known_weights),
                   {key: np.concatenate([case[key] for case in open_parts]) for key in ('X', 'groups', 'novel')},
                   np.concatenate(open_weights))


def fit_heads(data, excluded=None):
    keep = np.ones(len(data.candidate_weight), bool) if excluded is None else ~np.isin(data.candidates['groups'], excluded)
    x = {key: value[keep] for key, value in data.candidates.items()}
    sample = data.candidate_weight[keep]
    starts = blocks(x)
    # The tree sees balanced positive and competitor weights per query, while
    # the network uses a conditional softmax over the entire retrieved list.
    count = np.repeat(np.diff(starts), np.diff(starts))
    tree_weight = np.where(x['y'], sample, sample / np.maximum(count - 1, 1))
    trees = HistGradientBoostingClassifier(max_iter=103, max_leaf_nodes=15, min_samples_leaf=72,
                                            l2_regularization=24., learning_rate=.068, random_state=3209)
    trees.fit(x['X'][:, -78:], x['y'], sample_weight=tree_weight * 5.)
    net = CandidateMLP(seed=50737, epochs=12).fit(x, sample_weight=sample)
    use = np.ones(len(data.novelty_weight), bool) if excluded is None else ~np.isin(data.novelty['groups'], excluded)
    x, y = data.novelty['X'][use], data.novelty['novel'][use]
    weights = data.novelty_weight[use]
    boost = HistGradientBoostingClassifier(max_iter=128, max_leaf_nodes=12, min_samples_leaf=64,
                                            l2_regularization=21., learning_rate=.057, random_state=6218)
    boost.fit(x, y, sample_weight=weights)
    scale = FeatureScale().fit(x)
    linear = LogisticRegression(C=.035, max_iter=200).fit(scale.transform(x), y, sample_weight=weights)
    return trees, net, boost, scale, linear


def forecast(target, context, learn, excluded, output):
    trees, net, boost, scale, linear = learn
    row = np.ones(len(target['query']), dtype=bool) if excluded is None else np.isin(target['groups'], excluded)
    use = row & (target['names'] != UNKNOWN)
    if use.any():
        x = {key: target[key][use] for key in ('X', 'query', 'groups', 'names', 'y')}
        p = trees.predict_proba(x['X'][:, -78:])[:, 1]
        output['tree'][use] = p / np.maximum(1 - p, .06)
        output['net'][use] = net.predict(x)
    fresh = np.ones(len(context['query']), dtype=bool) if excluded is None else np.isin(context['groups'], excluded)
    if fresh.any():
        features = context['X'][fresh]
        output['novel'][fresh] = (.66 * boost.predict_proba(features)[:, 1]
                                  + .34 * linear.predict_proba(scale.transform(features))[:, 1])


def empty(data, context):
    return {'tree': np.zeros(len(data['y']), dtype=np.float32), 'net': np.zeros(len(data['y']), dtype=np.float32),
            'novel': np.full(len(context['query']), np.nan)}


def ensemble(data, inferred):
    assert np.isfinite(inferred['novel']).all()
    hgb, names = probability_consensus(data, inferred['tree'], data['neighbors'], data['links'], .24)
    mlp, peer = probability_consensus(data, inferred['net'], data['neighbors'], data['links'], .24)
    assert np.array_equal(names, peer)
    known = names != UNKNOWN
    return names[known], .48 * hgb[:, known] + .52 * mlp[:, known], inferred['novel']


def anchor(pack, before):
    mass = pack[6].copy()
    names = pack[7]
    available = np.ones(mass.shape, dtype=bool)
    rows = np.arange(len(before))
    for rank in range(5):
        proposal = before[:, rank]
        keep = proposal != UNKNOWN
        col = np.searchsorted(names, proposal[keep])
        assert np.array_equal(names[col], proposal[keep])
        chosen = rows[keep]
        leader = np.where(available[keep], mass[keep], -1.).argmax(axis=1)
        memory = mass[chosen, col].copy()
        mass[chosen, col] = mass[chosen, leader]
        mass[chosen, leader] = memory
        available[chosen, col] = False
    return mass


def placement(before):
    found = before == UNKNOWN
    return np.where(found.any(axis=1), found.argmax(axis=1), 5)


def anchor_novelty(known, prior, rank):
    ordered = np.sort(known, axis=1)[:, -5:][:, ::-1]
    lower = np.column_stack([ordered, np.zeros(len(known))])
    upper = np.column_stack([ordered[:, :1], ordered])
    rows = np.arange(len(rank))
    lo, hi = lower[rows, rank], upper[rows, rank]
    odds = prior / np.maximum(1. - prior, 1e-8)
    bounded = np.clip(odds, .96 * lo + .04 * hi, .04 * lo + .96 * hi)
    # First place gives a lower bound on novelty odds and no upper bound.
    anchored = np.where(rank == 0, np.maximum(odds, lo + .005), bounded)
    return anchored / (1. + anchored)


def move_rank(pack, before, proposal, settings, old, allowed=None):
    known_weight, novel_weight, cutoff = settings
    new_names, new_known, novel = proposal
    names = pack[7]
    columns = np.searchsorted(names, new_names)
    assert np.array_equal(names[columns], new_names)
    p = (1. - known_weight) * old
    p[:, columns] += known_weight * new_known
    order = np.argsort(-p, axis=1, kind='stable')[:, :5]
    rank = placement(before)
    original_rank = rank.copy()
    confidence = np.maximum((1. - pack[5]) * old.max(axis=1), pack[5])
    if novel_weight:
        probability = np.clip(anchor_novelty(old, pack[5], rank), .002, .998)
        calibrated = expit((1. - novel_weight) * logit(probability) +
                           novel_weight * logit(np.clip(novel, .002, .998)))
        vals = np.take_along_axis(p, order, axis=1)
        rank = (vals * (1. - calibrated[:, None]) > calibrated[:, None]).sum(axis=1)
        rank = np.clip(rank, np.maximum(0, original_rank - 1), np.minimum(5, original_rank + 1))
    result = insert_novel(names[order].astype(before.dtype), rank)
    blocked = confidence > cutoff
    if allowed is not None:
        blocked |= ~allowed
    result[blocked] = before[blocked]
    if known_weight == 0.:
        result[rank == original_rank] = before[rank == original_rank]
    return result


def ap(pack, order):
    truth = np.where(pack[1]['novel'], UNKNOWN, pack[1]['groups'])
    return ((truth[:, None] == order) / np.arange(1, 6)).sum(axis=1)


def validate(pack, before, revised, weight):
    delta = ap(pack, revised) - ap(pack, before)
    return {'baseline': score(pack[0], before), 'candidate': score(pack[0], revised),
            'weighted_gain': float(np.average(delta, weights=weight)),
            'first_changes': int((before[:, 0] != revised[:, 0]).sum())}


def view_availability(train, frame, species, seed, pack, before, proposal):
    gallery, query = catalog_split(train, frame, species, seed)
    assert np.array_equal(query, pack[1]['query'])
    pose = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    labels = frame.iloc[gallery].identity.to_numpy()
    vg, vq = pose[gallery], pose[query]
    known = before != UNKNOWN
    incumbent = before[np.arange(len(before)), known.argmax(axis=1)]
    challenger = proposal[0][proposal[1].argmax(axis=1)]

    def missing(names):
        return (vq != 'missing') & ~((vq[:, None] == vg) & (names[:, None] == labels)).any(axis=1)

    first, second = missing(incumbent), missing(challenger)
    return {'incumbent': first, 'proposed': second, 'either': first | second, 'both': first & second}


def freeze_references(train, frame, features, prior, current):
    FOLDER.mkdir(exist_ok=True)
    graph_base = pd.read_csv(ROOT / PUBLISHED).set_index('id').predictions
    latest = pd.read_csv(ROOT / SOURCE).set_index('id').predictions
    np.random.seed(29641)
    for species in SPLITS:
        baselines = {}
        _, output = query_link_reference(train, frame, features, species, prior[species], current[species]['setting'],
                                         graph_base, validation_orders=baselines)
        if output is not None:
            query, _, ordering = output
            assert np.array_equal(latest.loc[frame.iloc[query].id], [' '.join(row) for row in ordering])
        for seed, (pack, order) in baselines.items():
            original, case, _, _, _, open_mass, known_mass, names = pack
            np.savez_compressed(
                FOLDER / f'{species}_{seed}_reference.npz',
                before=order, open_mass=open_mass, known_mass=known_mass, labels=names,
                row_query=original['query'], row_label=original['names'],
                row_groups=original['groups'], row_y=original['y'],
                query=case['query'], groups=case['groups'], novel=case['novel'])
        print(species, 'incumbent validation orders reproduced', flush=True)


def run_species(train, frame, features, species, prior, current, public):
    baselines = {}
    for path in FOLDER.glob(f'{species}_*_reference.npz'):
        seed = int(path.stem.split('_')[1])
        saved = read(path)
        original = {key: saved[name] for key, name in (('query', 'row_query'), ('names', 'row_label'),
                                                      ('groups', 'row_groups'), ('y', 'row_y'))}
        case = {key: saved[key] for key in ('query', 'groups', 'novel')}
        pack = (original, case, None, None, None, saved['open_mass'], saved['known_mass'], saved['labels'])
        baselines[seed] = pack, saved['before']
    assert TEST_LIKE_SEED in baselines and set(SPLITS[species]) <= baselines.keys()
    targets = {seed: read(CACHE / f'{species}_{seed}.npz') for seed in baselines}
    target_domain = domain_columns(read(CACHE / f'{species}_test.npz'))
    training = assemble(species, target_domain)
    context = {seed: novelty_features(data) for seed, data in targets.items()}
    hypotheses = {seed: empty(data, context[seed]) for seed, data in targets.items()}
    all_groups = train.loc[train.species == species, 'identity'].to_numpy()
    files = {seed: FOLDER / f'{species}_{seed}_posterior.npz' for seed in baselines}
    if all(path.exists() for path in files.values()):
        hypotheses = {}
        for seed, path in files.items():
            saved = read(path)
            assert np.array_equal(saved['query'], targets[seed]['query'])
            hypotheses[seed] = {key: saved[key] for key in ('tree', 'net', 'novel')}
    else:
        for number, (_, selection) in enumerate(GroupKFold(4).split(all_groups, groups=all_groups), 1):
            omitted = np.unique(all_groups[selection])
            learn = fit_heads(training, omitted)
            for seed, data in targets.items():
                forecast(data, context[seed], learn, omitted, hypotheses[seed])
            print(species, 'episodic OOF fold', number, 'ready', flush=True)
        for seed, path in files.items():
            np.savez_compressed(path, query=targets[seed]['query'], **hypotheses[seed])
    forecasts = {seed: ensemble(data, hypotheses[seed]) for seed, data in targets.items()}
    references = {seed: anchor(*case) for seed, case in baselines.items()}
    weights = {seed: sample_importance(domain_columns(data), target_domain) for seed, data in targets.items()}
    dev = SPLITS[species]
    masks = {seed: view_availability(train, frame, species, seed, *case, forecasts[seed])
             for seed, case in baselines.items()}

    def benchmark(policy, seeds, guard=None):
        report = {}
        for seed in seeds:
            pack, before = baselines[seed]
            assert np.array_equal(pack[1]['query'], context[seed]['query'])
            result = move_rank(pack, before, forecasts[seed], policy, references[seed], masks[seed].get(guard))
            report[seed] = validate(pack, before, result, weights[seed])
        return report

    performance = {policy: benchmark(policy, dev) for policy in POLICIES}
    candidates = {}
    for name, predicate in (
            ('known_identity', lambda t: t[0] > 0 and t[1] == 0),
            ('novelty', lambda t: t[0] == 0 and t[1] > 0),
            ('joint', lambda t: t[0] > 0 and t[1] > 0)):
        def merit(policy):
            changes = performance[policy].values()
            dq = [r['candidate']['all'] - r['baseline']['all'] for r in changes]
            dw = [r['weighted_gain'] for r in changes]
            return .35 * np.mean(dq) + .45 * np.mean(dw) + .20 * np.min(dq)
        candidates[name] = max((p for p in POLICIES if predicate(p)), key=merit)
    audits = {name: benchmark(policy, baselines) for name, policy in candidates.items()}
    specialist = {
        (p, gate): benchmark(p, dev, gate)
        for p in POLICIES if p[0] > 0 and p[1] == 0 for gate in ('incumbent', 'proposed', 'either', 'both')
    }
    def specialist_merit(choice):
        values = specialist[choice].values()
        delta = [r['candidate']['all'] - r['baseline']['all'] for r in values]
        return np.mean(delta) + .4 * min(delta)
    crossed, gate = max(specialist, key=specialist_merit)
    candidates['cross_view'] = crossed
    audits['cross_view'] = benchmark(crossed, baselines, gate)
    accepted = [name for name, record in audits.items() if all(
        r['candidate']['all'] >= r['baseline']['all'] - .5 / r['baseline']['queries']
        for r in record.values())
        and record[TEST_LIKE_SEED]['weighted_gain'] > 0
        and record[TEST_LIKE_SEED]['candidate']['all'] > record[TEST_LIKE_SEED]['baseline']['all']]
    use = max(accepted, key=lambda name: sum(audits[name][s]['weighted_gain'] for s in dev)) if accepted else None
    summary = {'selected': use, 'settings': candidates, 'cross_view_gate': gate,
               'validation': audits, 'episode_weight_cases': len(training.novelty_weight)}
    if use is None:
        return summary, None
    novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
    pack = prepare(train, frame, features, species, 'test', prior, current, novelty)
    ids = frame.iloc[pack[1]['query']].id
    before = np.asarray(public.loc[ids].str.split().tolist())
    data = read(CACHE / f'{species}_test.npz')
    target = novelty_features(data)
    assert np.array_equal(pack[1]['query'], target['query'])
    inferred = empty(data, target)
    forecast(data, target, fit_heads(training), None, inferred)
    proposal = ensemble(data, inferred)
    allowed = view_availability(train, frame, species, 'test', pack, before, proposal)[gate] if use == 'cross_view' else None
    revised = move_rank(pack, before, proposal, candidates[use], anchor(pack, before), allowed)
    summary['test_first_changes'] = int((before[:, 0] != revised[:, 0]).sum())
    return summary, pd.Series([' '.join(row) for row in revised], index=ids)


def merge_submissions(train, test):
    incumbent = pd.read_csv(ROOT / SOURCE)
    output = incumbent.copy()
    applied = {}
    for species in SPLITS:
        result = json.loads((ROOT / f'episodic_ranker_results_{species}.json').read_text())
        if result['selected'] is None:
            continue
        if species == 'hyena':
            confirmation = json.loads((ROOT / 'episodic_hyena_confirmation_results.json').read_text())
            baseline, candidate = confirmation['baseline'], confirmation['candidate']
            if candidate['all'] < baseline['all'] - .5 / baseline['queries']:
                continue
        branch = pd.read_csv(ROOT / result['file'])
        verify_submission(branch, test, train)
        take = test.species == species
        assert branch.loc[~take].equals(incumbent.loc[~take])
        output.loc[take, 'predictions'] = branch.loc[take, 'predictions']
        applied[species] = result['file']
    verify_submission(output, test, train)
    assert set(output.id).isdisjoint(train.id)
    filename = SOURCE
    if not output.equals(incumbent):
        filename = 'submission_cross_view_specialist.csv'
        output.to_csv(ROOT / filename, index=False)
    print(json.dumps({'filename': filename, 'branches': applied,
                      'updated_rows': int(output.predictions.ne(incumbent.predictions).sum())}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--species', choices=SPLITS)
    operation.add_argument('--merge', action='store_true')
    args = parser.parse_args()
    train, test, frame, features = load()
    if args.merge:
        merge_submissions(train, test)
        return
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    species = args.species
    if species is None:
        freeze_references(train, frame, features, prior, current)
        return
    assert (FOLDER / f'{species}_summary.json').exists()
    public = pd.read_csv(ROOT / SOURCE)
    report, revised = run_species(train, frame, features, species, prior[species], current[species]['setting'],
                                  public.set_index('id').predictions)
    if revised is not None:
        mask = test.species == species
        public.loc[mask, 'predictions'] = public.loc[mask, 'id'].map(revised)
        verify_submission(public, test, train)
        report['file'] = f'submission_episodic_{species}.csv'
        public.to_csv(ROOT / report['file'], index=False)
    (ROOT / f'episodic_ranker_results_{species}.json').write_text(json.dumps(report, indent=2) + '\n')
    print(species, report['selected'], json.dumps(report['settings']), flush=True)


if __name__ == '__main__':
    main()
