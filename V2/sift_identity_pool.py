"""Retrieve identities by pooling rare visual-word evidence across sightings."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz
from sklearn.preprocessing import normalize

from gallery_metric_modes import split_for
from hard_example_training import hard_split
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN, novelty_fitting, score
from pose_rank_pipeline import verify_submission
from retrieval_refinement import BASE, SPECIES, SPLITS, prepare
from run_listwise import CALIBRATION, CONFIRMATION
from viewpoint_transfer import order
from wildlife import ROOT, load


def accumulate(matrix, classes, size):
    assignment = csr_matrix((np.ones(len(classes), dtype=np.float32), (classes, np.arange(len(classes)))),
                            shape=(size, len(classes)))
    return (assignment @ matrix).tocsr()


def score_visual_words(index, gallery, query, labels, views):
    names, g = np.unique(labels[gallery], return_inverse=True)
    binary = index.copy()
    binary.data.fill(1.)
    count = len(names)
    observed = accumulate(binary[gallery], g, count)
    coverage = np.asarray((observed > 0).sum(axis=0)).ravel()
    idf = np.sqrt(np.log1p(count / (1. + coverage))).astype(np.float32)
    query_norm = normalize(binary[query].multiply(idf))
    pooled = observed.copy()
    pooled.data = np.sqrt(pooled.data)
    prototype = normalize(pooled.multiply(idf))
    template = (query_norm @ prototype.T).toarray()

    # The same visual word in two independent gallery sightings carries more
    # weight than a word shared only with a single photo.
    repeats = observed.copy()
    repeats.data = np.log1p(np.maximum(repeats.data - 1, 0))
    repeats.eliminate_zeros()
    repeated = (query_norm @ normalize(repeats.multiply(idf)).T).toarray()
    g_views, q_views = views[gallery], views[query]
    local = template.copy()
    available = np.zeros(template.shape, dtype=bool)
    for pose in np.unique(q_views):
        rows = np.flatnonzero(q_views == pose)
        real = g_views == pose
        if real.sum() < 20 or pose == 'missing':
            available[rows] = True
            continue
        subset = accumulate(binary[gallery[real]], g[real], count)
        present = np.asarray(subset.sum(axis=1)).ravel() > 0
        available[rows] = present
        subset.data = np.sqrt(subset.data)
        direct = (query_norm[rows] @ normalize(subset.multiply(idf)).T).toarray()
        local[rows] = np.where(present, .65 * direct + .35 * template[rows], template[rows])
    scores = np.stack([template, .75 * template + .25 * repeated, .50 * template + .50 * local], axis=2)
    return {'names': names.astype(str), 'scores': scores, 'observed': available}


def run_species(train, test, frame, x, species, prior, current, output):
    index = load_npz(ROOT / f'sift_inverted_{species}.npz')
    pool = np.full(len(frame), -1, dtype=int)
    pool[frame.species.to_numpy() == species] = np.arange(index.shape[0])
    labels = frame.identity.to_numpy()
    local_labels = labels[pool >= 0]
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())[pool >= 0]
    novelty = novelty_fitting(train, frame, x) if species == 'hyena' else None
    baseline = (0, 0., 'all')
    options = [baseline, *((channel, weight, 'all') for channel in (0, 1, 2) for weight in (.15, .30, .50))]
    audits = {}
    for seed in SPLITS[species]:
        pack = prepare(train, frame, x, species, seed, prior, current, novelty)
        original, case, before, *_ = pack
        gallery, query = (hard_split(train, frame, species, seed, 'view')
                          if species == 'hyena' and seed == SPLITS[species][-1] else split_for(train, frame, species, seed))
        assert np.array_equal(query, case['query'])
        scores = score_visual_words(index, pool[gallery], pool[query], local_labels, views)
        if seed == CALIBRATION:
            chosen = max(options, key=lambda setting: score(original, order(pack, scores, setting))['all'])
        result = {'baseline': score(original, before), 'candidate': score(original, order(pack, scores, chosen))}
        known = case['novel'] == 0
        proposal = scores['names'][np.argsort(-scores['scores'][:, :, 1], axis=1)[:, :5]]
        result['sift_known_map'] = float(((proposal == labels[query, None]) / np.arange(1, 6)).sum(axis=1)[known].mean())
        audits[str(seed)] = result
        print(species, seed, chosen, result, flush=True)
    use = chosen != baseline and all(c['candidate']['all'] > c['baseline']['all'] for c in audits.values())
    result = {'selected': use, 'setting': chosen, 'validation': audits}
    if use:
        gallery, query = split_for(train, frame, species, 'test')
        pack = prepare(train, frame, x, species, 'test', prior, current, novelty)
        assert np.array_equal(query, pack[1]['query'])
        result_matrix = score_visual_words(index, pool[gallery], pool[query], local_labels, views)
        before, after = pack[2], order(pack, result_matrix, chosen)
        ids = frame.iloc[query].id
        assert np.array_equal(output.set_index('id').loc[ids, 'predictions'], [' '.join(row) for row in before])
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(
            pd.Series([' '.join(row) for row in after], index=ids))
        result['top1_changes'] = int((before[:, 0] != after[:, 0]).sum())
    return result


def main():
    train, test, frame, features = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species']
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species']
    base = pd.read_csv(ROOT / BASE)
    output = base.copy()
    report = {sp: run_species(train, test, frame, features, sp, prior[sp], current[sp]['setting'], output)
              for sp in SPECIES}
    verify_submission(output, test, train)
    filename = BASE if output.equals(base) else 'submission_sift_identity_pool.csv'
    if filename != BASE:
        output.to_csv(ROOT / filename, index=False)
    (ROOT / 'sift_identity_pool_results.json').write_text(json.dumps(
        {'recommendation': filename, 'rows': len(output), 'species': report}, indent=2) + '\n')


if __name__ == '__main__':
    main()
