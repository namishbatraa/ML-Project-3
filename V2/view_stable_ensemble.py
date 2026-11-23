"""Compare the viewpoint-stable metrics and their combination with local specialists."""
import argparse

import numpy as np

from activation_copula import retrieve as activation
from appearance_hulls import retrieve as hulls
from catalog_counterfactual import SECONDARY
from collaborative_ranker import SIGNALS, run
from current_portfolio_forecasts import CACHE, REFERENCE, prepare
from gallery_metric_modes import TEST_LIKE_SEED
from partial_sift_transport import retrieve as texture
from retrieval_refinement import SPLITS
from view_stable_subspaces import retrieve as stable
from wildlife import load


def grouped(train, frame, x, species, seed):
    base = stable(train, frame, x, species, seed)
    score = [base['X'][:, :, [1, 2, 3, 4]]]
    for loader, eligible in [(activation, [1]), (hulls, [2, 4]), (texture, [3, 4])]:
        extra = loader(train, frame, x, species, seed)
        assert np.array_equal(base['query'], extra['query']) and np.array_equal(base['names'], extra['names'])
        score.append(extra['X'][:, :, eligible])
    return {**base, 'X': np.concatenate(score, axis=2)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS, default='leopard')
    parser.add_argument('--standalone', action='store_true')
    args = parser.parse_args()
    train, test, frame, x = load()
    prepare(train, frame, x)
    seeds = (*SPLITS[args.species], TEST_LIKE_SEED, SECONDARY[args.species])
    if args.standalone:
        SIGNALS['view_stable_subspaces'] = (stable, (1, 2, 3, 4))
        signal = 'view_stable_subspaces'
    else:
        SIGNALS['view_stable_ensemble'] = (grouped, tuple(range(9)))
        signal = 'view_stable_ensemble'
    run(train, test, frame, x, args.species, seeds, signal, archive=CACHE, reference=REFERENCE)
