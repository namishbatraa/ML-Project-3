"""Build supervised gallery episodes with controlled missing views and unknowns."""
import argparse
import json

import numpy as np

from appearance_stress import features_for_gallery
from identity_likelihood import viewpoint_groups
from multi_retrieval import build
from pose_rank_pipeline import read
from test_like_splits import simulated
from verify_query_rank import PairEvidence, blocks
from wildlife import ROOT, load


EPISODES = (28319, 61327, 75149)
FOLDER = ROOT / 'episodic_gallery_cache'


def design(species):
    p = json.loads((ROOT / 'test_like_split_results.json').read_text())[species]['simulation_settings']
    novel, cohort, held, keep_novel, keep_known, spread = p
    return {
        EPISODES[0]: tuple(p),
        EPISODES[1]: (max(.15, novel - .07), .35, .59, keep_novel, keep_known, True),
        EPISODES[2]: (min(.37, novel + .09), .50, .25, .65, min(.43, keep_known + .055), False),
    }


def prepare(train, frame, x, species, extractor, vlad, seed, parameters):
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / f'{species}_{seed}.npz'
    if path.exists():
        checkpoint = read(path)
        gallery, query = checkpoint['gallery'], checkpoint['held_out']
        rows = {k: v for k, v in checkpoint.items() if k not in ('gallery', 'held_out')}
    else:
        gallery, query = simulated(train, extractor, species, *parameters, seed=seed)
        assert len(np.intersect1d(gallery, query)) == 0
        assert max(gallery.max(), query.max()) < len(train)
        _, _, rows, neighbors, links = features_for_gallery(frame, x, species, gallery, query, extractor)
        rows = dict(rows, neighbors=neighbors, links=links)
        np.savez_compressed(path, gallery=gallery, held_out=query, **rows)
    assert np.array_equal(query, rows['query'][blocks(rows)[:-1]])
    data = build(train, frame, x, species, seed, extractor, vlad, rows, (rows['neighbors'], rows['links']),
                 gallery_split=(gallery, query))
    assert np.array_equal(query, data['query'][blocks(data)[:-1]])
    y, v = extractor.labels, viewpoint_groups(extractor.views)
    match = y[query, None] == y[gallery]
    novel = ~match.any(axis=1)
    no_view = ~novel & ~(match & (v[query, None] == v[gallery])).any(axis=1)
    return {'rows': len(query), 'gallery': len(gallery), 'novel': int(novel.sum()),
            'known_without_view': int(no_view.sum()), 'gallery_query_overlap': 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', required=True, choices=('hyena', 'leopard'))
    args = parser.parse_args()
    species = args.species
    train, _, frame, x = load()
    np.random.seed(41379)
    extractor = PairEvidence(frame, species)
    vlad = np.load(ROOT / f'sift_vlad_{species}.npy', mmap_mode='r')
    report = {}
    for seed, variables in design(species).items():
        stats = prepare(train, frame, x, species, extractor, vlad, seed, variables)
        report[seed] = stats
        print(species, seed, stats, flush=True)
    (FOLDER / f'{species}_summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
