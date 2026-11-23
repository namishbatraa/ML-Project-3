"""Test if confidently identified sightings resolve difficult query viewpoints."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from background_sift import CACHE as BACKGROUND
from catalog_counterfactual import SECONDARY
from collaborative_ranker import REFERENCE, evidence
from episodic_ranker import placement
from gallery_match_probability import CACHE as PHOTO
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN
from multi_retrieval import CACHE as RETRIEVAL
from pose_rank_pipeline import read, verify_submission
from portfolio_ranker import evaluate, paired_interval
from retrieval_refinement import SPLITS
from scene_context import retrieve as scene_scores
from sift_arbitration import move
from sift_query_links import CACHE as LOCAL, catalog_split
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


def geometry(species, seed, q):
    path = LOCAL / f'{species}_{seed}.npz'
    raw = np.zeros((len(q), len(q)), dtype=np.float32)
    masked = raw.copy()
    if not path.exists():
        return raw, masked
    local = read(path)
    assert np.array_equal(local['query'], q)
    a, b = local['a'], local['b']
    n = local['shape'][:, :2].min(axis=1)
    area = local['shape'][:, 2:].min(axis=1)
    raw[a, b] = raw[b, a] = (np.minimum(n / 20., 1.) * np.minimum(area / .24, 1.))**.5
    path = BACKGROUND / f'{species}_{seed}_features.npz'
    if path.exists():
        clean = read(path)
        assert np.array_equal(clean['query'], q) and np.array_equal(clean['edge_a'], a)
        assert np.array_equal(clean['edge_b'], b)
        m = clean['edge'][:, 3]
        span = clean['edge'][:, 4]
        masked[a, b] = masked[b, a] = (np.minimum(m / 18., 1.) * np.minimum(span / .22, 1.))**.5
    return raw, masked


def one_hop(species, seed, frame, extractor):
    gallery = read(PHOTO / f'{species}_{seed}.npz')
    query, names = gallery['query'], gallery['names']
    before, mass, novel, _, _, _ = evidence(species, seed, {
        **gallery, 'observed': np.zeros(gallery['X'].shape[:2], dtype=bool)})
    record = read(RETRIEVAL / f'{species}_{seed}.npz')
    assert np.array_equal(record['query'][blocks(record)[:-1]], query)
    q = len(query)
    link = np.zeros((q, q), dtype=np.float32)
    link[np.arange(q)[:, None], record['neighbors']] = record['links']
    link = np.maximum(link, link.T)
    raw = np.asarray(extractor.raw[np.ix_(query, query)])
    w = extractor.local[query]
    white = np.asarray(extractor.white[np.ix_(w, w)])
    shape, cleaned = geometry(species, seed, query)
    # A link survives a weak descriptor match if foreground geometry
    # provides independent support in both directions.
    local = np.where(shape > .48, .54 + .32 * shape + .14 * np.maximum(raw, 0.), 0.)
    filtered = np.where(cleaned > .40, .50 + .35 * cleaned + .15 * np.maximum(white, 0.), 0.)
    link = np.maximum.reduce([link, local, filtered])
    np.fill_diagonal(link, 0.)
    modes = viewpoint_groups(frame.iloc[query].viewpoint.fillna('missing').to_numpy())
    donor = mass.argmax(axis=1)
    prior_novel = placement(before.before)
    confidence = mass[np.arange(q), donor] * (1. - novel)
    confidence = np.where(prior_novel == 0, 0., confidence)
    return SimpleNamespace(audit=before, mass=mass, novel=novel, donor=donor, confidence=confidence,
                           query=query, names=names, modes=modes, link=link, local=local, cleaned=filtered)


def two_hop(base, floor):
    graph = np.where(base.link >= floor, base.link, 0.)
    support = np.zeros_like(graph)
    # Keep the best path through one intermediary. Long chains can
    # accumulate unrelated sightings and do not supply new evidence here.
    for row in range(len(graph)):
        active = np.flatnonzero(graph[row])
        if len(active):
            path = graph[row, active, None] * graph[active]
            support[row] = path.max(axis=0)
    np.fill_diagonal(support, 0.)
    return support


def candidates(base, path):
    row = np.arange(len(base.query))
    quality = np.sqrt(base.confidence)
    lead = base.mass.max(axis=1) * (1. - base.novel)
    capable = (base.confidence >= .50)[None, :] & (lead[:, None] < .90)
    direct = base.link * quality
    triangle = (.70 * base.link + .30 * path) * quality
    # Cross-view paths must start with an actual match signal from the
    # receiver. An uncorroborated visual bridge cannot assign a first rank.
    complementary = np.maximum(base.link, .92 * path) * quality
    opposite = ((base.modes[:, None] != base.modes) & (base.modes[:, None] != 'missing') &
                (base.modes != 'missing')[None, :])
    methods = {
        'direct': (direct, base.link >= .87),
        'local': (np.maximum(base.local, base.cleaned) * quality,
                  np.maximum(base.local, base.cleaned) >= .86),
        'triangle': (triangle, (base.link >= .82) & (path >= .62)),
        'two_hop': (complementary, (path >= .71) | (base.link >= .91)),
        'other_view': (complementary, opposite & ((path >= .71) | (base.link >= .91))),
    }
    result = {}
    for mode, (score, use) in methods.items():
        score = np.where(use & capable, score, 0.)
        witness = score.argmax(axis=1)
        winner = base.donor[witness]
        result[mode] = (winner, score[row, witness], base.confidence[witness], witness)
    return result


def corroborated(base, scene, proposals):
    assert np.array_equal(scene['query'], base.query) and np.array_equal(scene['names'], base.names)
    row = np.arange(len(base.query))
    position = placement(base.audit.before)
    first_known = base.audit.before[row, np.where(position == 0, 1, 0)]
    incumbent = np.searchsorted(base.names, first_known)
    texture = scene['X'][:, :, 1]
    context = scene['X'][:, :, 4]
    rows = texture.std(axis=1) > 1e-6
    sd = np.maximum(texture.std(axis=1), 1e-6)
    access = {}
    for method in ('direct', 'local', 'triangle', 'two_hop'):
        name, strength, confidence, link = proposals[method]
        margin = (texture[row, name] - texture[row, incumbent]) / sd
        best = (texture.max(axis=1) - texture[row, name]) / sd
        stronger = context[row, name] >= context[row, incumbent]
        agree = rows & stronger & ((margin > .10) | ((name == incumbent) & (best < .8)))
        active = np.where(agree, strength + .055 * np.tanh(np.maximum(margin, 0.)), 0.)
        access[method + '_scene'] = (name, active, confidence, link)
    return access


def output(base, proposals, setting):
    method, floor, action = setting
    identity, certainty, trust, _ = proposals[method]
    result = base.audit.before.copy()
    receivers = np.flatnonzero((certainty >= floor) & (trust >= .58))
    for i in receivers:
        label = base.names[identity[i]]
        previous = base.audit.before[i]
        known = previous[previous != UNKNOWN]
        if action == 'joint' and previous[0] == UNKNOWN and certainty[i] >= floor + .045:
            pool = np.concatenate(([label], known[known != label]))
            result[i] = np.insert(pool[:4].astype(result.dtype), 1, UNKNOWN)
        elif action == 'known' or previous[0] != UNKNOWN:
            result[i] = move(previous, label, 0)
        elif label not in known:
            result[i] = move(previous, label, 1)
    return result


def diagnostic(train, frame, species, seed, base, hypotheses):
    gallery, query = catalog_split(train, frame, species, seed)
    assert np.array_equal(query, base.query)
    truth = frame.identity.to_numpy()
    poses = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    cross = base.audit.known & ~((truth[query, None] == truth[gallery]) &
                                (poses[query, None] == poses[gallery])).any(axis=1)
    misses = ~(base.audit.before == base.audit.target[:, None]).any(axis=1)
    score = {}
    for method, (lead, power, reliability, witness) in hypotheses.items():
        active = (power >= .64) & (reliability >= .58)
        correct = base.names[lead] == base.audit.target
        same = truth[query[witness]] == truth[query]
        score[method] = {'receivers': int(active.sum()), 'correct_donors': int((correct & active).sum()),
                         'same_animal_links': int((active & same).sum()),
                         'absent_from_top_five': int((active & correct & misses).sum()),
                         'correct_cross_view': int((active & correct & cross).sum())}
    return score


def run(train, test, frame, features, species, official, with_context):
    development = SPLITS[species]
    checks = (*development, TEST_LIKE_SEED, SECONDARY[species])
    extractor = PairEvidence(frame, species)

    def setup(s):
        base = one_hop(species, s, frame, extractor)
        proposals = candidates(base, two_hop(base, .76))
        if with_context:
            details = scene_scores(train, frame, features, species, s)
            proposals = corroborated(base, details, proposals)
        return base, proposals

    cases = {s: setup(s) for s in checks}
    alternatives = [(source, f, mode) for source in cases[checks[0]][1] for f in (.64, .72, .80, .88)
                    for mode in ('known', 'joint')]

    def check(s, option):
        base, info = cases[s]
        return evaluate(base.audit, output(base, info, option))

    def merit(option):
        entries = [check(s, option) for s in development]
        delta = [v['candidate'] - v['baseline'] for v in entries]
        return .62 * np.mean([v['weighted_gain'] for v in entries]) + .38 * np.mean(delta) + .55 * min(delta)

    setting = {mode: max([o for o in alternatives if o[-1] == mode], key=merit) for mode in ('known', 'joint')}
    checked = {mode: {s: check(s, opt) for s in checks} for mode, opt in setting.items()}
    available = [m for m, v in checked.items() if all(
        p['candidate'] >= p['baseline'] - .5 / p['queries'] for p in v.values()) and all(
        v[s]['candidate'] > v[s]['baseline'] and v[s]['weighted_gain'] > 0 for s in (TEST_LIKE_SEED, SECONDARY[species]))]
    selected = max(available, key=lambda k: merit(setting[k])) if available else None
    result = {'selected': selected, 'settings': setting, 'validation': checked,
              'retrieval': {s: diagnostic(train, frame, species, s, *case) for s, case in cases.items()}}
    if selected:
        policy = setting[selected]
        base, info = setup('test')
        order = output(base, info, policy)
        query = frame.iloc[base.query].id
        mask = test.species.eq(species)
        official.loc[mask, 'predictions'] = official.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in order], index=query))
        result['paired_95_percent_intervals'] = {
            s: paired_interval(cases[s][0].audit, output(*cases[s], policy))
            for s in (TEST_LIKE_SEED, SECONDARY[species])}
        result['test_first_changes'] = int((base.audit.before[:, 0] != order[:, 0]).sum())
    print(species, selected, setting, result['retrieval'][TEST_LIKE_SEED], flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS)
    parser.add_argument('--context', action='store_true')
    args = parser.parse_args()
    train, test, frame, x = load()
    original = pd.read_csv(ROOT / REFERENCE)
    revised = original.copy()
    report = {'reference': REFERENCE, 'species': {}}
    for sp in ([args.species] if args.species else SPLITS):
        report['species'][sp] = run(train, test, frame, x, sp, revised, args.context)
    verify_submission(revised, test, train)
    assert set(revised.id).isdisjoint(train.id)
    suffix = '_context' if args.context else ''
    suffix += f'_{args.species}' if args.species else ''
    if not revised.equals(original):
        report['candidate'] = f'submission_sighting_bridges{suffix}.csv'
        revised.to_csv(ROOT / report['candidate'], index=False)
    (ROOT / f'sighting_bridges_results{suffix}.json').write_text(json.dumps(report, indent=2) + '\n')
