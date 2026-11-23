"""Use high-confidence query evidence to adapt gallery prototypes to new views."""
import json

import numpy as np
import pandas as pd

from gallery_metric_modes import gallery_space, split_for
from hard_example_training import hard_split
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN, novelty_fitting, score
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, prepare
from run_listwise import CALIBRATION, CONFIRMATION
from sighting_consensus import graph_groups
from viewpoint_transfer import order
from wildlife import ROOT, load, normalize


def prototype_cosine(g_sum, q, q_views, anchors, classes, weights, components, pose):
    gallery_count = len(g_sum)
    if pose is None:
        rows = np.arange(len(q))
        take = np.ones(len(anchors), dtype=bool)
    else:
        rows = np.flatnonzero(q_views == pose)
        take = q_views[anchors] == pose
    a = anchors[take]
    c = classes[take]
    weighted = q[a] * weights[take, None]
    updated = g_sum.copy()
    np.add.at(updated, c, weighted)
    result = q[rows] @ normalize(updated).T
    support = np.bincount(c, weights=weights[take], minlength=gallery_count)
    available = np.broadcast_to(support > .20, result.shape).copy()
    for group in np.intersect1d(components[a], components[rows]):
        exclude = components[a] == group
        dst = np.flatnonzero(components[rows] == group)
        labels, index = np.unique(c[exclude], return_inverse=True)
        delta = np.zeros((len(labels), q.shape[1]), dtype=np.float32)
        np.add.at(delta, index, weighted[exclude])
        reduced = updated[labels] - delta
        remove = np.bincount(index, weights=weights[take][exclude])
        result[np.ix_(dst, labels)] = q[rows[dst]] @ normalize(reduced).T
        available[np.ix_(dst, labels)] = (support[labels] - remove) > .20
    return result, available


def build(pack, features, gallery, query, identities, views, data):
    names, g_classes = np.unique(identities[gallery], return_inverse=True)
    g, q = gallery_space(features, gallery, query, g_classes)
    gv, qv = views[gallery], views[query]
    known_mass = pack[6]
    strong = known_mass.max(axis=1)
    novelty = pack[5]
    expected = pack[7][known_mass.argmax(axis=1)]
    cols = np.searchsorted(names, expected).clip(0, len(names) - 1)
    confident = (strong >= .86) & (novelty < .14) & (names[cols] == expected) & (pack[2][:, 0] != UNKNOWN)
    anchors = np.flatnonzero(confident)
    groups = graph_groups(data['neighbors'], data['links'], .971)
    trust = .35 + .50 * np.clip((strong[anchors] - .86) / .14, 0, 1)
    # One near-duplicate component contributes at most as much as one
    # independent sighting, even if it contains a long photo burst.
    _, component, counts = np.unique(groups[anchors], return_inverse=True, return_counts=True)
    weight = trust / counts[component]
    g_sum = np.zeros((len(names), g.shape[1]), dtype=np.float32)
    np.add.at(g_sum, g_classes, g)
    regular = q @ normalize(g_sum).T
    updated, support = prototype_cosine(g_sum, q, qv, anchors, cols[anchors], weight, groups, None)
    gallery_direct = np.stack([(q @ g[g_classes == c].T).max(axis=1) for c in range(len(names))], axis=1)
    view_level = regular.copy()
    original = regular.copy()
    view_support = support.copy()
    observed = np.ones(support.shape, dtype=bool)
    for view in np.unique(qv):
        if view == 'missing':
            continue
        g_view = gv == view
        q_view = qv == view
        has_view = np.bincount(g_classes[g_view], minlength=len(names)) > 0
        observed[q_view] = has_view
        direct = np.zeros_like(g_sum)
        np.add.at(direct, g_classes[g_view], g[g_view])
        old = q[q_view] @ normalize(direct).T
        new, usable = prototype_cosine(direct, q, qv, anchors, cols[anchors], weight, groups, view)
        view_level[q_view] = np.where(usable | has_view, new, updated[q_view])
        original[q_view] = np.where(has_view, old, regular[q_view])
        view_support[q_view] = usable | support[q_view]
    old = .65 * gallery_direct + .20 * regular + .15 * original
    transferred = .65 * gallery_direct + .20 * updated + .15 * view_level
    same_view = .56 * gallery_direct + .14 * updated + .30 * view_level
    # Restrict changes to identities with independent query support.
    transferred = np.where(view_support, transferred, old)
    same_view = np.where(view_support, same_view, old)
    return {'names': names.astype(str), 'scores': np.stack([old, transferred, same_view], axis=2),
            'observed': observed, 'anchors': len(anchors)}


def run_species(train, test, frame, x, species, prior, current, output):
    identity = frame.identity.to_numpy()
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    unchanged = (0, 0., 'all')
    options = [unchanged, *((source, weight, gate) for source in (1, 2)
                            for weight in (.15, .30, .5) for gate in ('all', 'missing'))]
    audits = {}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        gallery, query = (hard_split(train, frame, species, seed, 'view')
                          if species == 'hyena' and seed == SPLITS['hyena'][-1] else split_for(train, frame, species, seed))
        assert np.array_equal(query, pack[1]['query'])
        data = read(CACHE / f'{species}_{seed}.npz')
        proposal = build(pack, x, gallery, query, identity, views, data)
        if seed == CALIBRATION:
            frozen = max(options, key=lambda cfg: score(pack[0], order(pack, proposal, cfg))['all'])
        result = {'baseline': score(pack[0], pack[2]), 'candidate': score(pack[0], order(pack, proposal, frozen)),
                  'anchors': proposal['anchors']}
        audits[str(seed)] = result
        print(species, seed, frozen, result, flush=True)
    okay = frozen != unchanged and all(v['candidate']['all'] > v['baseline']['all'] for v in audits.values())
    report = {'selected': okay, 'setting': frozen, 'validation': audits}
    if okay:
        pack = prepare(train, frame, x, species, 'test', prior, current, novelty)
        gallery, query = split_for(train, frame, species, 'test')
        assert np.array_equal(query, pack[1]['query'])
        data = read(CACHE / f'{species}_test.npz')
        proposal = build(pack, x, gallery, query, identity, views, data)
        ids = frame.iloc[query].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in pack[2]])
        new = order(pack, proposal, frozen)
        take = test.species == species
        output.loc[take, 'predictions'] = output.loc[take, 'id'].map(pd.Series([' '.join(row) for row in new], index=ids))
        report['top1_changes'] = int((new[:, 0] != pack[2][:, 0]).sum())
    return report


def main():
    train, test, frame, features = load()
    previous = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    results = {sp: run_species(train, test, frame, features, sp, prior[sp], previous[sp]['setting'], output)
               for sp in SPECIES}
    verify_submission(output, test, train)
    name = BASE if output.equals(base) else 'submission_query_prototypes.csv'
    if name != BASE:
        output.to_csv(ROOT / name, index=False)
    (ROOT / 'query_prototype_results.json').write_text(json.dumps(
        {'recommendation': name, 'rows': len(output), 'species': results}, indent=2) + '\n')


if __name__ == '__main__':
    main()
