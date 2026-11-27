"""Learn gallery identities from real and interpolated cross-view descriptors."""
import argparse

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from identity_likelihood import viewpoint_groups
from shared_view_metric import SCENARIOS, SPECIES, VIEW_CODES, inputs, species_codes
from sift_query_links import catalog_split
from wildlife import ROOT, load, normalize


CACHE = ROOT / 'gallery_view_classifier_cache'


def augment(design, embedding, pose, label, seed=23719):
    rng = np.random.default_rng(seed)
    n = len(embedding)
    sibling = np.arange(n)
    for name in np.unique(label):
        i = np.flatnonzero(label == name)
        if len(i) < 2:
            continue
        for j in i:
            other = i[(pose[i] != pose[j]) & (i != j)]
            if not len(other):
                other = i[i != j]
            sibling[j] = rng.choice(other)
    amount = rng.uniform(.26, .73, size=(n, 1)).astype(np.float32)
    image = normalize(amount * embedding + (1 - amount) * embedding[sibling])
    description = amount * design[:, -7:] + (1 - amount) * design[sibling, -7:]
    return np.column_stack([image * 13., description])


class Classifier:
    """One hidden layer and weighted softmax trained on gallery descriptors."""

    def __init__(self, dimension, classes, rng):
        self.layers = [
            rng.normal(0., np.sqrt(2. / dimension), size=(dimension, 224)).astype(np.float32),
            np.zeros(224, dtype=np.float32),
            rng.normal(0., .030, size=(224, classes)).astype(np.float32),
            np.zeros(classes, dtype=np.float32),
        ]
        self.rng = rng

    def transform(self, x):
        a, b, c, d = self.layers
        return np.maximum(x @ a + b, 0.) @ c + d

    def fit(self, x, y, weight):
        m = [np.zeros_like(w) for w in self.layers]
        v = [np.zeros_like(w) for w in self.layers]
        step = 0
        rng = self.rng
        for epoch in range(37):
            ids = rng.permutation(len(y))
            rate = .00115 if epoch < 24 else .00042
            for start in range(0, len(ids), 192):
                batch = ids[start:start + 192]
                input_ = x[batch]
                a, b, c, d = self.layers
                h = np.maximum(input_ @ a + b, 0.)
                keep = (rng.random(h.shape) > .12).astype(np.float32) / .88
                masked = h * keep
                logits = masked @ c + d
                error = softmax(logits, axis=1)
                error[np.arange(len(batch)), y[batch]] -= 1.
                error *= (weight[batch] / np.maximum(weight[batch].sum(), 1e-6))[:, None]
                back = (error @ c.T) * keep * (h > 0.)
                gradients = [input_.T @ back + .00045 * a, back.sum(axis=0),
                             masked.T @ error + .00045 * c, error.sum(axis=0)]
                step += 1
                for i, (value, g) in enumerate(zip(self.layers, gradients)):
                    m[i] = .9 * m[i] + .1 * g
                    v[i] = .999 * v[i] + .001 * g**2
                    value -= rate * (m[i] / (1. - .9**step)) / (np.sqrt(v[i] / (1. - .999**step)) + 1e-7)
        return self


def score(train, frame, x, seeds):
    CACHE.mkdir(exist_ok=True)
    gallery, query = {}, {}
    for sp, seed in zip(SPECIES, seeds):
        gallery[sp], query[sp] = catalog_split(train, frame, sp, seed)
    g, q = np.concatenate(list(gallery.values())), np.concatenate(list(query.values()))
    selected = np.unique(np.r_[q, g])
    index = np.full(len(frame), -1, dtype=int)
    index[selected] = np.arange(len(selected))
    f = frame.iloc[selected]
    kind = species_codes(f.species.to_numpy())
    views = np.array([VIEW_CODES.get(p, 4) for p in viewpoint_groups(f.viewpoint.fillna('missing').to_numpy())])
    identity = f.identity.fillna('unlabeled').to_numpy().astype(str)
    training = np.isin(selected, g)
    assert not training[index[q]].any()
    design, coordinates = inputs(x[selected], kind, views, identity, training)
    names, label = np.unique(identity[training], return_inverse=True)
    base, v, pose = design[training], coordinates[training], views[training]
    examples = augment(base, v, pose, label)
    raw = np.concatenate([base, examples])
    targets = np.tile(label, 2)
    size = np.bincount(label)[label].astype(np.float32)
    weights = 1. / np.maximum(size, 3.)**.40
    weight = np.r_[weights, .66 * weights]
    regression = LogisticRegression(C=.80, max_iter=150, tol=.0007).fit(raw, targets, sample_weight=weight)
    net = Classifier(base.shape[1], len(names), np.random.default_rng(13671)).fit(raw, targets, weight)
    for sp, seed in zip(SPECIES, seeds):
        ref = index[gallery[sp]]
        take = index[query[sp]]
        alphabet = np.unique(identity[ref])
        columns = np.searchsorted(names, alphabet)
        tree = regression.decision_function(design[take])[:, columns]
        deep = net.transform(design[take])[:, columns]
        similarity = coordinates[take] @ coordinates[ref].T
        proto = np.stack([similarity[:, identity[ref] == name].max(axis=1) for name in alphabet], axis=1)
        aligned = np.stack([proto, tree, deep, .55 * tree + .45 * deep, .65 * proto + .35 * tree / 9.], axis=2)
        np.savez_compressed(CACHE / f'{sp}_{seed}.npz', query=query[sp], names=alphabet.astype(str), X=aligned)
        print(sp, seed, len(query[sp]), 'evaluation sightings scored by interpolated-view classifiers', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=int, choices=range(len(SCENARIOS)))
    parser.add_argument('--validation-only', action='store_true')
    args = parser.parse_args()
    train, _, frame, x = load()
    options = (SCENARIOS[:-1] if args.validation_only else SCENARIOS) if args.scenario is None else (SCENARIOS[args.scenario],)
    for mapping in options:
        if not all((CACHE / f'{sp}_{seed}.npz').exists() for sp, seed in zip(SPECIES, mapping)):
            score(train, frame, x, mapping)


if __name__ == '__main__':
    main()
