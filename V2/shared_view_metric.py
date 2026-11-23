"""Train an identity-disjoint cross-species metric for cross-view retrieval."""
import argparse

import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from sklearn.utils.extmath import randomized_svd

from catalog_counterfactual import SECONDARY
from identity_likelihood import viewpoint_groups
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'shared_view_metric_cache'
RESIDUAL_CACHE = ROOT / 'shared_view_residual_cache'
SCENARIOS = ((6300, 6300), (51901, 51901), (90131, 44291), (73991, 73991),
             (SECONDARY['hyena'], SECONDARY['leopard']), ('test', 'test'))
SPECIES = ('hyena', 'leopard')
VIEW_CODES = {'left': 0, 'right': 1, 'front': 2, 'back': 3}


def inputs(features, species, viewpoint, identities, train):
    initial = normalize(features).astype(np.float32)
    for kind in range(2):
        mask = train & (species == kind)
        initial[species == kind] -= initial[mask].mean(axis=0)
        values, labels = initial[mask], identities[mask]
        _, classes = np.unique(labels, return_inverse=True)
        totals = np.zeros((int(classes.max()) + 1, values.shape[1]), dtype=np.float32)
        np.add.at(totals, classes, values)
        means = totals / np.bincount(classes)[:, None]
        residual = values - means[classes]
        for pose in range(5):
            seen = viewpoint[mask] == pose
            shift = residual[seen].sum(axis=0) / (seen.sum() + 90.)
            initial[(species == kind) & (viewpoint == pose)] -= .72 * shift
    support = initial[train]
    # Balance species contribution to the same PCA basis.
    s = (np.bincount(species[train]).mean() / np.bincount(species[train]))**.25
    _, spectral, directions = randomized_svd(support * s[species[train], None], n_components=320,
                                               n_iter=4, random_state=83059)
    projected = normalize(initial @ (directions.T / np.maximum(spectral, 1e-4)**.20)).astype(np.float32)
    context = np.column_stack([np.eye(5)[viewpoint] * .56, np.eye(2)[species] * .45]).astype(np.float32)
    design = np.column_stack([projected * 13., context])
    return design, projected


def gallery_pairs(vectors, species, classes, pose, seed):
    """Select strong opposite-view positives and matched-view hard impostors."""
    rng = np.random.default_rng(seed)
    parts = []
    for kind in (0, 1):
        nodes = np.flatnonzero(species == kind)
        g = vectors[nodes]
        labels, view = classes[nodes], pose[nodes]
        values = g @ g.T
        different = labels[:, None] != labels
        rows, to, rival, cross = [], [], [], []
        for name in np.unique(labels):
            group = np.flatnonzero(labels == name)
            if len(group) < 2:
                continue
            for a in group:
                siblings = group[group != a]
                for v in np.unique(view[siblings]):
                    preferred = siblings[view[siblings] == v]
                    ordered = preferred[np.argsort(-values[a, preferred], kind='stable')]
                    positive = np.unique(np.r_[ordered[0], rng.choice(ordered[:6], min(2, len(ordered)), replace=False)])
                    negative = np.flatnonzero(different[a] & (view == v))
                    if len(negative) < 6:
                        negative = np.flatnonzero(different[a])
                    candidates = negative[np.argpartition(-values[a, negative], min(len(negative) - 1, 11))[:12]]
                    negative = candidates[np.argsort(-values[a, candidates], kind='stable')]
                    adversary = np.r_[negative[:2], rng.choice(negative, min(4, len(negative)), replace=False)]
                    for p in positive:
                        sample = rng.choice(adversary, 3, replace=True)
                        rows.extend([a] * len(sample))
                        to.extend([p] * len(sample))
                        rival.extend(sample.tolist())
                        cross.extend([float(v != view[a])] * len(sample))
        a, p, n = (nodes[np.asarray(y, dtype=int)] for y in (rows, to, rival))
        labels, size = np.unique(classes[a], return_counts=True)
        rarity = 1. / np.sqrt(size[np.searchsorted(labels, classes[a])])
        weight = rarity * (.40 + 1.6 * np.asarray(cross))
        parts.append((a, p, n, weight / weight.sum()))
    return parts


class Metric:
    """Small dense metric network with viewpoint and species context."""

    def __init__(self, dimension, seed, residual=False):
        self.rng = np.random.default_rng(seed)
        self.residual = residual
        output = dimension - 7 if residual else 112
        scale = .017 if residual else np.sqrt(1 / 192)
        self.parameters = [
            self.rng.normal(0, np.sqrt(2 / dimension), size=(dimension, 192)).astype(np.float32),
            np.zeros(192, dtype=np.float32),
            self.rng.normal(0, scale, size=(192, output)).astype(np.float32),
            np.zeros(output, dtype=np.float32),
        ]

    def forward(self, x, base):
        a, b, c, d = self.parameters
        hidden = np.maximum(x @ a + b, 0.)
        raw = hidden @ c + d
        if self.residual:
            raw = base + .16 * raw
        norm = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-7)
        return hidden, raw / norm, norm

    def fit(self, design, base, examples, iterations=510):
        m = [np.zeros_like(v) for v in self.parameters]
        v = [np.zeros_like(w) for w in self.parameters]
        rng = self.rng
        for step in range(1, iterations + 1):
            batches = []
            for a, p, n, w in examples:
                index = rng.choice(len(a), 96 if len(examples) > 1 else 192, p=w)
                batches.append(np.column_stack([a[index], p[index], n[index]]))
            triplets = np.concatenate(batches)
            a, p, n = triplets.T
            ids, indices = np.unique(triplets.ravel(), return_inverse=True)
            ai, pi, ni = indices.reshape(triplets.shape).T
            x = design[ids]
            h, z, norm = self.forward(x, base[ids])
            zx, zp, zn = z[ai], z[pi], z[ni]
            delta = np.einsum('ij,ij->i', zx, zn - zp)
            baseline = np.einsum('ij,ij->i', base[a], base[n] - base[p])
            penalty = expit((.68 * delta + .32 * baseline + .075) / .13) * (.68 / (.13 * len(a)))
            dz = np.zeros_like(z)
            np.add.at(dz, ai, penalty[:, None] * (zn - zp))
            np.add.at(dz, pi, -penalty[:, None] * zx)
            np.add.at(dz, ni, penalty[:, None] * zx)
            if self.residual:
                dz += .6 * (z - base[ids]) / len(ids)
            du = (dz - (dz * z).sum(axis=1, keepdims=True) * z) / norm
            if self.residual:
                du *= .16
            dh = (du @ self.parameters[2].T) * (h > 0)
            gradient = [x.T @ dh, dh.sum(axis=0), h.T @ du, du.sum(axis=0)]
            lr = .0010 if step <= iterations * .7 else .00040
            for i, (value, g) in enumerate(zip(self.parameters, gradient)):
                if i % 2 == 0:
                    g += .0007 * value
                m[i] = .9 * m[i] + .1 * g
                v[i] = .999 * v[i] + .001 * g**2
                value -= lr * (m[i] / (1. - .9**step)) / (np.sqrt(v[i] / (1. - .999**step)) + 1e-7)
        return self

    def transform(self, x, base):
        return self.forward(x, base)[1]


def identity_scores(score, classes, length):
    order = np.argsort(classes, kind='stable')
    start = np.r_[0, np.bincount(classes, minlength=length).cumsum()[:-1]]
    return np.maximum.reduceat(score[:, order], start, axis=1)


def benchmark_scenario(train, frame, x, seeds, residual=True):
    destination = RESIDUAL_CACHE if residual else CACHE
    destination.mkdir(exist_ok=True)
    galleries, queries = {}, {}
    for species, seed in zip(SPECIES, seeds):
        galleries[species], queries[species] = catalog_split(train, frame, species, seed)
    q = np.concatenate(list(queries.values()))
    g = np.concatenate(list(galleries.values()))
    remain = np.unique(np.r_[q, g])
    storage = np.full(len(frame), -1, dtype=int)
    storage[remain] = np.arange(len(remain))
    f = frame.iloc[remain]
    kinds = species_codes(f.species.to_numpy())
    view = np.array([VIEW_CODES.get(pose, 4) for pose in viewpoint_groups(f.viewpoint.fillna('missing').to_numpy())])
    labels = f.identity.fillna('unlabeled').to_numpy().astype(str)
    is_gallery = np.isin(remain, g)
    names = {species: np.unique(frame.iloc[rows].identity.to_numpy()).astype(str) for species, rows in galleries.items()}
    model_output = {species: np.full((len(queries[species]), len(names[species]), 5), np.nan, dtype=np.float32)
                    for species in SPECIES}
    if seeds[0] == 'test':
        slices = (None,)
    else:
        # Exclude validation animals even when other gallery sightings of
        # those animals are available later for nearest-neighbor scoring.
        qlabels = labels[storage[q]]
        slices = tuple(np.unique(qlabels[j]) for _, j in GroupKFold(4).split(qlabels, groups=qlabels))
    for fold, held in enumerate(slices, 1):
        keep = is_gallery if held is None else is_gallery & ~np.isin(labels, held)
        design, embedding = inputs(x[remain], kinds, view, labels, keep)
        sample = gallery_pairs(embedding[keep], kinds[keep], labels[keep], view[keep], 42816 + fold)
        shared = Metric(design.shape[1], 92831 + fold, residual).fit(design[keep], embedding[keep], sample)
        z_shared = shared.transform(design, embedding)
        for j, species in enumerate(SPECIES):
            selected = np.ones(len(queries[species]), dtype=bool) if held is None else np.isin(
                labels[storage[queries[species]]], held)
            if not selected.any():
                continue
            own = Metric(design.shape[1], 92831 + fold, residual).fit(design[keep], embedding[keep], [sample[j]],
                                                                        iterations=510)
            g_idx, q_idx = storage[galleries[species]], storage[queries[species][selected]]
            classes = np.searchsorted(names[species], labels[g_idx])
            joint = z_shared[q_idx] @ z_shared[g_idx].T
            z_own = own.transform(design, embedding)
            single = z_own[q_idx] @ z_own[g_idx].T
            original = embedding[q_idx] @ embedding[g_idx].T
            values = (original, joint, single, .62 * original + .38 * joint,
                      .60 * original + .24 * joint + .16 * single)
            model_output[species][selected] = np.stack(
                [identity_scores(s, classes, len(names[species])) for s in values], axis=2)
        print(seeds, 'identity-disjoint metric fold', fold, 'ready', flush=True)
    for species, seed in zip(SPECIES, seeds):
        scores = model_output[species]
        assert np.isfinite(scores).all()
        np.savez_compressed(destination / f'{species}_{seed}.npz', query=queries[species], names=names[species], X=scores)


def species_codes(labels):
    codes = np.searchsorted(np.asarray(SPECIES), labels)
    assert np.array_equal(np.asarray(SPECIES)[codes], labels)
    return codes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=int, choices=range(len(SCENARIOS)))
    parser.add_argument('--direct', action='store_true')
    args = parser.parse_args()
    train, _, frame, x = load()
    destination = CACHE if args.direct else RESIDUAL_CACHE
    use = SCENARIOS if args.scenario is None else (SCENARIOS[args.scenario],)
    for seeds in use:
        if not all((destination / f'{name}_{seed}.npz').exists() for name, seed in zip(SPECIES, seeds)):
            benchmark_scenario(train, frame, x, seeds, residual=not args.direct)


if __name__ == '__main__':
    main()
