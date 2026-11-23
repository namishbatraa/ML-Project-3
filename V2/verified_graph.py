"""Propagate gallery identity evidence through a graph of verified pairs."""
import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from gallery_metric_modes import split_for
from hard_example_training import mix_order
from known_identity_head import UNKNOWN, novelty_fitting, score
from novelty_gate import pair_predictions
from pose_rank_pipeline import read, verify_submission
from preference_ranker import BASE, LEOPARD_EXTRA, reference
from run_listwise import CALIBRATION, CONFIRMATION
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


CACHE = ROOT / 'verified_graph_cache'
CUTOFFS = (.40, .60, .80)
CHANNELS = ('direct', 'diffusion', 'best_path', 'combined')


def pair_graph(extractor, gallery, queries):
    """Fit the edge scorer on gallery labels and score candidate edges."""
    model = extractor.fit_pair_classifier(gallery)
    nodes = np.r_[gallery, queries]
    local = extractor.local[nodes]
    indexes = extractor.evidence_index[nodes][:, nodes].tocsr()
    n_gallery, n = len(gallery), len(nodes)
    a, b = [], []
    for lo in range(0, n, 96):
        hi = min(lo + 96, n)
        target = nodes[lo:hi]
        white = extractor.white[np.ix_(local[lo:hi], local)]
        raw = extractor.raw[np.ix_(target, nodes)]
        candidate = np.zeros(white.shape, dtype=bool)
        for sim, k in ((white, 24), (raw, 12)):
            top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
            np.put_along_axis(candidate, top, True, axis=1)
        candidate[indexes[lo:hi].nonzero()] = True
        candidate[np.arange(hi - lo), np.arange(lo, hi)] = False
        left, right = np.where(candidate)
        a.append(left + lo)
        b.append(right)
    directional = csr_matrix((np.ones(sum(map(len, a))), (np.concatenate(a), np.concatenate(b))), shape=(n, n))
    symmetric = directional.maximum(directional.T)
    left, right = symmetric.nonzero()
    keep = left < right
    left, right = left[keep], right[keep]
    keep = (right >= n_gallery)  # Gallery nodes are clamped and need no internal edges.
    left, right = left[keep], right[keep]
    probabilities = np.empty(len(left), dtype=np.float32)
    for start in range(0, len(left), 65000):
        stop = min(start + 65000, len(left))
        a, b = left[start:stop], right[start:stop]
        estimated, geom = pair_predictions(extractor, model, nodes[a], nodes[b])
        reciprocal = np.asarray(directional[a, b]).ravel() * np.asarray(directional[b, a]).ravel() > 0
        sufficient_sift = np.maximum(geom[:, 4], geom[:, 5]) >= 8
        probabilities[start:stop] = estimated * np.where(reciprocal | sufficient_sift, 1., .80)
    return csr_matrix((np.r_[probabilities, probabilities], (np.r_[left, right], np.r_[right, left])), shape=(n, n))


def gallery_injection(qg, classes, count, maximum):
    if maximum:
        output = np.zeros((qg.shape[0], count), dtype=np.float32)
        row, col = qg.nonzero()
        np.maximum.at(output, (row, classes[col]), np.asarray(qg[row, col]).ravel())
        return output
    indicator = csr_matrix((np.ones(len(classes)), (np.arange(len(classes)), classes)), shape=(len(classes), count))
    return (qg @ indicator).toarray().astype(np.float32)


def propagate(graph, assigned, n_gallery, cutoff):
    ids, classes = np.unique(assigned, return_inverse=True)
    scores = graph.copy()
    scores.data = np.maximum((scores.data - cutoff) / (1. - cutoff), 0.)
    scores.eliminate_zeros()
    g = scores[n_gallery:, :n_gallery].tocsr()
    q = scores[n_gallery:, n_gallery:].tocsr()
    direct = gallery_injection(g, classes, len(ids), True)
    # Include a small leakage term: a chain of weak links should not become
    # a confident match simply because it is its component's only exit.
    denominator = np.asarray(q.sum(axis=1) + g.sum(axis=1)).ravel() + .55
    impulse = gallery_injection(g, classes, len(ids), False) / denominator[:, None]
    transition = (diags(.87 / denominator) @ q).astype(np.float32).tocsr()
    diffuse = impulse.copy()
    for _ in range(16):
        diffuse = impulse + transition @ diffuse

    # This head uses a best path rather than a sum of votes, limiting the
    # effect of a long burst of almost identical photos.
    best = direct.copy()
    row, col = q.nonzero()
    weights = np.asarray(q[row, col]).ravel()
    for _ in range(3):
        revised = best.copy()
        for start in range(0, len(row), 8000):
            end = start + 8000
            value = .88 * weights[start:end, None] * best[col[start:end]]
            np.maximum.at(revised, row[start:end], value)
        best = revised
    return ids.astype(str), np.stack([direct, diffuse, best, .35 * direct + .35 * best + .30 * diffuse], axis=2)


def fetch(train, frame, features, species, seed, ext):
    path = CACHE / f'{species}_{seed}.npz'
    gallery, queries = split_for(train, frame, species, seed)
    if path.exists():
        record = read(path)
        assert np.array_equal(record['queries'], queries)
        return record
    graph = pair_graph(ext, gallery, queries)
    print(species, seed, 'verified graph', len(gallery), 'gallery', len(queries), 'queries', graph.nnz, 'directed edges', flush=True)
    assigned = frame.identity.to_numpy()[gallery]
    results = [propagate(graph, assigned, len(gallery), cutoff) for cutoff in CUTOFFS]
    record = {'names': results[0][0], 'channels': np.stack([s for _, s in results], axis=0), 'queries': queries}
    np.savez_compressed(path, **record)
    return record


def normalized(data, graph, key):
    threshold, metric, power = key
    source = graph['channels'][CUTOFFS.index(threshold), :, :, CHANNELS.index(metric)]
    mass = source.clip(0.)**power
    total = mass.sum(axis=1, keepdims=True)
    return mass / np.maximum(total, 1e-12), total.ravel() > 0


def graph_order(data, base, names, graph, setting):
    ordinary = mix_order(base, names, base, names, (0., 'joint'))
    if setting is None:
        return ordinary
    cutoff, channel, power, weight = setting
    probability, present = normalized(data, graph, (cutoff, channel, power))
    # Do not move novelty or override very confident existing predictions.
    usable = present & (base.max(axis=1) < .92)
    if usable.any():
        ordinary[usable] = mix_order(base[usable], names, probability[usable], graph['names'], (weight, 'known'))
    return ordinary


def audit(train, frame, features, species, ext, seed, prior, novelty, configuration):
    data, mass, names, _ = reference(train, frame, features, species, seed, prior, novelty)
    network = fetch(train, frame, features, species, seed, ext)
    assert np.array_equal(data['query'][blocks(data)[:-1]], network['queries'])
    before = score(data, graph_order(data, mass, names, network, None))
    if configuration is None:
        choices = list(product(CUTOFFS, CHANNELS, (1.5, 3.), (.20, .40, .60)))
        configuration = max(choices, key=lambda cfg: score(data, graph_order(data,mass,names,network,cfg))['all'])
    candidate = graph_order(data, mass, names, network, configuration)
    result = {'baseline': before, 'chosen': score(data, candidate)}
    print(species, seed, configuration, result, flush=True)
    return result, configuration


def run_species(train, test, frame, x, species, prior, output):
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    ext = PairEvidence(frame, species)
    initial, frozen = audit(train, frame, x, species, ext, CALIBRATION, prior, novelty, None)
    confirm, _ = audit(train, frame, x, species, ext, CONFIRMATION, prior, novelty, frozen)
    report = {'settings': frozen, 'splits': {str(CALIBRATION): initial, str(CONFIRMATION): confirm}}
    selected = all(m['chosen']['all'] >= m['baseline']['all'] + .001 for m in (initial, confirm))
    if selected and species == 'leopard':
        additional, _ = audit(train, frame, x, species, ext, LEOPARD_EXTRA, prior, novelty, frozen)
        report['extra'] = additional
        selected = additional['chosen']['all'] >= additional['baseline']['all']
    report['selected'] = selected
    if not selected:
        return report
    base, mass, names, _ = reference(train, frame, x, species, 'test', prior, novelty)
    g = fetch(train, frame, x, species, 'test', ext)
    ids = frame.iloc[g['queries']].id
    a, b = graph_order(base, mass, names, g, None), graph_order(base, mass, names, g, frozen)
    assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in a])
    assert np.array_equal(a == UNKNOWN, b == UNKNOWN)
    values = pd.Series([' '.join(row) for row in b], index=ids)
    mask = test.species == species
    output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(values)
    report['test_top1_changes'] = int((a[:, 0] != b[:, 0]).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'))
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    train, test, frame, x = load()
    hard = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    baseline = pd.read_csv(ROOT / BASE)
    output = baseline.copy()
    reports = {sp: run_species(train, test, frame, x, sp, hard[sp], output)
               for sp in ((args.species,) if args.species else ('hyena', 'leopard'))}
    verify_submission(output, test, train)
    suffix = f'_{args.species}' if args.species else ''
    name = f'submission_verified_graph{suffix}.csv' if not output.equals(baseline) else BASE
    if name != BASE:
        output.to_csv(ROOT / name, index=False)
    result = {'recommendation': name, 'rows': len(output), 'species': reports}
    for seed in (CALIBRATION, CONFIRMATION):
        sub = [(rec['splits'][str(seed)], rec['selected']) for rec in reports.values()]
        sizes = [m['baseline']['queries'] for m, _ in sub]
        result[str(seed)] = {'baseline': float(np.average([m['baseline']['all'] for m, _ in sub], weights=sizes)),
                             'selected': float(np.average([m['chosen' if use else 'baseline']['all'] for m, use in sub], weights=sizes)),
                             'queries': sum(sizes)}
    (ROOT / f'verified_graph_results{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
