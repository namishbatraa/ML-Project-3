"""Retrieve individual animals using continuous SIFT texture distributions."""
import argparse

import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from catalog_counterfactual import SECONDARY
from gallery_metric_modes import TEST_LIKE_SEED
from local_match_audit import points_for
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_inverted import read_descriptors
from sift_query_links import catalog_split
from sift_vlad import root_sift
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'texture_fisher_cache'


def fit_dictionary(images, gallery_count, rng):
    sample = []
    for descriptors, _ in images[:gallery_count]:
        if len(descriptors):
            sample.append(descriptors[rng.choice(len(descriptors), min(18, len(descriptors)), replace=False)])
    x = np.concatenate(sample)
    if len(x) > 48000:
        x = x[rng.choice(len(x), 48000, replace=False)]
    principal = PCA(n_components=23, random_state=38853).fit(x)
    spread = (principal.explained_variance_ / np.median(principal.explained_variance_))**.30
    reduced = principal.transform(x) / spread
    mixture = GaussianMixture(n_components=24, covariance_type='diag', max_iter=65, n_init=1,
                               init_params='kmeans', reg_covar=2e-4, random_state=38853).fit(reduced)
    return principal, spread, mixture


def fisher(descriptors, xy, model):
    principal, spread, mixture = model
    if not len(descriptors):
        shape = mixture.means_.size
        return np.zeros(2 * shape, dtype=np.float32), np.zeros(2 * shape, dtype=np.float32)
    x = principal.transform(descriptors) / spread
    probability = mixture.predict_proba(x)
    bounded = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1.)
    distance = np.square((bounded - .5) / np.array([.39, .32])).sum(axis=1)
    foreground = .20 + .80 * np.exp(-.5 * distance)
    variance = np.maximum(mixture.covariances_, 2e-4)
    prior = np.sqrt(mixture.weights_)[:, None]

    def encode(w):
        responsibility = probability * w[:, None]
        mass = responsibility.sum(axis=0)[:, None]
        p1 = responsibility.T @ x
        p2 = responsibility.T @ (x**2)
        mean = mixture.means_
        var = (p2 - 2 * mean * p1 + (mean**2) * mass) / variance - mass
        location = (p1 - mean * mass) / np.sqrt(variance)
        vector = np.r_[(location / prior).ravel(), (.75 * var / prior / np.sqrt(2.)).ravel()]
        return normalize((np.sign(vector) * np.sqrt(np.abs(vector)))[None])[0].astype(np.float32)

    return encode(np.ones(len(x))), encode(foreground)


def retrieve(train, frame, species, seed):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f'{species}_{seed}.npz'
    gallery, query = catalog_split(train, frame, species, seed)
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], query)
        return saved
    positions = np.r_[gallery, query]
    data = []
    for position, name in zip(positions, frame.iloc[positions].id):
        labeled = position < len(train)
        data.append((root_sift(read_descriptors(name, labeled)), points_for(name, labeled)))
    dictionary = fit_dictionary(data, len(gallery), np.random.default_rng(25529))
    pooled = [fisher(descriptors, points, dictionary) for descriptors, points in data]
    raw, weighted = (np.stack(values).astype(np.float32) for values in zip(*pooled))
    y = frame.iloc[gallery].identity.to_numpy()
    names, codes, size = np.unique(y, return_inverse=True, return_counts=True)
    order = np.argsort(codes, kind='stable')
    first = np.r_[0, size.cumsum()[:-1]]
    prototypes = np.zeros((len(names), weighted.shape[1]), dtype=np.float32)
    np.add.at(prototypes, codes, weighted[:len(gallery)])
    scores = [np.maximum.reduceat(values[len(gallery):] @ values[:len(gallery)][order].T, first, axis=1)
              for values in (raw, weighted)]
    scores.append(weighted[len(gallery):] @ normalize(prototypes).T)
    table = np.stack([*scores, .35 * scores[0] + .40 * scores[1] + .25 * scores[2]], axis=2)
    result = {'names': names.astype(str), 'query': query, 'X': table}
    np.savez_compressed(path, **result)
    print(species, seed, len(query), 'sightings scored by Fisher texture vectors', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=SPLITS, required=True)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--validation-only', action='store_true')
    args = parser.parse_args()
    train, _, frame, _ = load()
    seeds = ((TEST_LIKE_SEED, SPLITS[args.species][-1]) if args.pilot else
             (*SPLITS[args.species], TEST_LIKE_SEED, SECONDARY[args.species], 'test'))
    if args.validation_only:
        seeds = tuple(seed for seed in seeds if seed != 'test')
    for seed in seeds:
        retrieve(train, frame, args.species, seed)


if __name__ == '__main__':
    main()
