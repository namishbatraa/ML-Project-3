"""Train a plain fully connected gallery embedding with a contrastive loss."""
import argparse
import json

import numpy as np
from scipy.special import softmax

from gallery_metric_modes import gallery_space, split_for
from identity_likelihood import viewpoint_groups
from wildlife import ROOT, load, normalize


class EmbeddingMLP:
    """Two-layer NumPy network. Only labeled gallery photos enter training."""

    def __init__(self, seed=25011, iterations=480):
        self.rng = np.random.default_rng(seed)
        self.iterations = iterations

    def forward(self, x):
        a, b, c, d = self.layers
        hidden = np.maximum(x @ a + b, 0.)
        unnormalized = hidden @ c + d
        scales = np.maximum(np.linalg.norm(unnormalized, axis=1, keepdims=True), 1e-7)
        return hidden, unnormalized / scales, scales

    def fit(self, original, ids, views):
        self.scale = np.sqrt(original.shape[1]) * .7
        x = original * self.scale
        rng = self.rng
        self.layers = [rng.normal(size=(x.shape[1], 192)).astype(np.float32) * np.sqrt(2 / x.shape[1]),
                       np.zeros(192, dtype=np.float32),
                       rng.normal(size=(192, 128)).astype(np.float32) * np.sqrt(1 / 192),
                       np.zeros(128, dtype=np.float32)]
        m = [np.zeros_like(w) for w in self.layers]
        v = [np.zeros_like(w) for w in self.layers]
        classes = [np.flatnonzero(ids == label) for label in np.unique(ids)]
        classes = [members for members in classes if len(members) >= 2]
        beta, number = .12, min(32, len(classes))
        for step in range(1, self.iterations + 1):
            selected = rng.choice(len(classes), number, replace=False)
            batch = []
            for k in selected:
                members = classes[k]
                a = rng.choice(members)
                options = members[views[members] != views[a]]
                if not len(options):
                    options = members[members != a]
                b = rng.choice(options)
                remainder = members[(members != a) & (members != b)]
                c = rng.choice(remainder, min(len(remainder), 2), replace=False)
                batch.extend([a, b, *c])
            batch = np.asarray(batch)
            source = x[batch]
            hidden, z, norm = self.forward(source)
            scores = z @ z.T / beta
            np.fill_diagonal(scores, -1e6)
            desired = (ids[batch, None] == ids[batch]).astype(np.float32)
            desired *= 1 + .65 * (views[batch, None] != views[batch])
            np.fill_diagonal(desired, 0.)
            desired /= desired.sum(axis=1, keepdims=True)
            gradient = (softmax(scores, axis=1) - desired) / len(batch) / beta
            dz = (gradient + gradient.T) @ z
            du = (dz - (dz * z).sum(axis=1, keepdims=True) * z) / norm
            dh = (du @ self.layers[2].T) * (hidden > 0)
            gradient = [source.T @ dh, dh.sum(axis=0), hidden.T @ du, du.sum(axis=0)]
            rate = .0012 if step <= 360 else .00045
            for i, (value, d) in enumerate(zip(self.layers, gradient)):
                if i % 2 == 0:
                    d += .00035 * value
                m[i] *= .9
                m[i] += .1 * d
                v[i] *= .999
                v[i] += .001 * d**2
                value -= (rate / (1 - .9**step)) * m[i] / (np.sqrt(v[i] / (1 - .999**step)) + 1e-7)
        return self

    def transform(self, x):
        return self.forward(x * self.scale)[1]


def channels(features, gallery, queries, identities, viewpoint):
    names, classes = np.unique(identities[gallery], return_inverse=True)
    a, b = gallery_space(features, gallery, queries, classes)
    vg = viewpoint_groups(viewpoint[gallery])
    encoder = EmbeddingMLP().fit(a, classes, vg)
    standard = b @ a.T
    learned = encoder.transform(b) @ encoder.transform(a).T
    metrics = {'linear': standard, 'contrastive': learned, 'blended': .72 * standard + .28 * learned}
    return names, {label: np.stack([sim[:, classes == i].max(axis=1) for i in range(len(names))], axis=1)
                   for label, sim in metrics.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', choices=('hyena', 'leopard'), default='leopard')
    args = parser.parse_args()
    train, _, frame, features = load()
    labels = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    report = {}
    for seed in (6300, 51901):
        g, q = split_for(train, frame, args.species, seed)
        names, results = channels(features, g, q, labels, views)
        known = np.isin(labels[q], names)
        shared = ((labels[q, None] == labels[g]) & (views[q, None] == views[g])).any(axis=1)
        other_view = known & ~shared
        report[seed] = {}
        for title, values in results.items():
            ranked = names[np.argsort(-values, axis=1)[:, :5]]
            ap = ((ranked == labels[q, None]) / np.arange(1, 6)).sum(axis=1)
            report[seed][title] = {'known': float(ap[known].mean()), 'different_view': float(ap[other_view].mean())}
        print(args.species, seed, report[seed], flush=True)
    (ROOT / f'contrastive_gallery_{args.species}.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
