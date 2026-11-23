"""Evaluate cross-view experts against the latest reproduced portfolio predictions."""
import argparse

import numpy as np

from activation_copula import retrieve as activation
from appearance_hulls import retrieve as hull
from catalog_counterfactual import SECONDARY
from collaborative_ranker import SIGNALS, run
from gallery_metric_modes import TEST_LIKE_SEED
from latest_portfolio_forecasts import CACHE, REFERENCE, prepare
from local_class_discriminants import retrieve as discriminant
from partial_sift_transport import retrieve as transport
from retrieval_refinement import SPLITS
from wildlife import load


def features(train, frame, x, species, seed):
    variants = [
        (hull, (1, 2, 4)),
        (discriminant, (1, 2, 4)),
        (activation, (1,)),
        (transport, (3, 4)),
    ]
    pieces = []
    reference = None
    for model, channels in variants:
        values = model(train, frame, x, species, seed)
        if reference is None:
            reference = values
        else:
            assert np.array_equal(reference['names'], values['names'])
            assert np.array_equal(reference['query'], values['query'])
        pieces.append(values['X'][:, :, channels])
    return {**reference, 'X': np.concatenate(pieces, axis=2)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', default='leopard', choices=SPLITS)
    args = parser.parse_args()
    train, test, frame, x = load()
    prepare(train, frame, x)
    seeds = (*SPLITS[args.species], TEST_LIKE_SEED, SECONDARY[args.species])
    SIGNALS['cross_view_specialists'] = (features, tuple(range(9)))
    run(train, test, frame, x, args.species, seeds, 'cross_view_specialists', archive=CACHE, reference=REFERENCE)
