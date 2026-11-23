"""A fast audit of a discriminative descriptor metric on hard positive pairs."""
import numpy as np
from sklearn.linear_model import LogisticRegression

from appearance_stress import stress_split
from cross_view_signal import gallery_projection
from wildlife import ROOT, load, normalize


def paired_metric(features, gallery, queries, labels):
    g, q = features[gallery], features[queries]
    # Per-sighting centering suppresses shifts in descriptor scale and offset.
    g = normalize(g - g.mean(axis=1, keepdims=True))
    q = normalize(q - q.mean(axis=1, keepdims=True))
    label = labels[gallery]
    center, project = gallery_projection(g, label)
    g = normalize((g - center) @ project)
    q = normalize((q - center) @ project)
    baseline = q @ g.T
    train_similarity = g @ g.T
    rng = np.random.default_rng(4827)
    pos_first, pos_second = [], []
    for identity in np.unique(label):
        ids = np.flatnonzero(label == identity)
        if len(ids) < 2:
            continue
        for anchor in ids:
            remaining = ids[ids != anchor]
            distance = train_similarity[anchor, remaining]
            lower_similarity = remaining[distance <= np.median(distance)]
            sampled = rng.choice(lower_similarity, min(4, len(lower_similarity)), replace=False)
            pos_first.extend([anchor] * len(sampled))
            pos_second.extend(sampled)
    different = label[:, None] != label[None, :]
    hard = np.argpartition(-np.where(different, train_similarity, -1), 20, axis=1)[:, :20]
    rng_columns = np.argsort(rng.random(hard.shape), axis=1)[:, :5]
    neg_second = np.take_along_axis(hard, rng_columns, axis=1).ravel()
    neg_first = np.repeat(np.arange(len(g)), 5)
    first = np.r_[pos_first, neg_first]
    second = np.r_[pos_second, neg_second]
    a, b = g[first], g[second]
    # Estimate which coordinates distinguish a true difficult match from a
    # visually close negative. Coordinate products and squared differences
    # preserve a cheap bilinear similarity at inference time.
    descriptors = np.column_stack([a * b, (a - b)**2]) * np.sqrt(g.shape[1])
    target = np.r_[np.ones(len(pos_first)), np.zeros(len(neg_second))]
    classifier = LogisticRegression(C=.03, solver='newton-cg', class_weight='balanced', max_iter=40)
    classifier.fit(descriptors, target)
    product, delta = np.split(classifier.coef_[0], 2)
    linear = (q * (product - 2 * delta)) @ g.T
    score = linear + (q**2 @ delta)[:, None] + (g**2 @ delta)[None, :]
    def standardize(a):
        return (a - a.mean(axis=1, keepdims=True)) / np.maximum(a.std(axis=1, keepdims=True), 1e-7)
    return [baseline, score, standardize(baseline) + .35 * standardize(score)]


def main():
    train, _, frame, x = load()
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    labels = frame.identity.to_numpy()
    for seed in (44291, 51901):
        gallery, queries = stress_split(train, 'leopard', raw, seed=seed)
        names = np.unique(labels[gallery])
        known = np.isin(labels[queries], names)
        paired = paired_metric(x, gallery, queries, labels)
        for variant, values in zip(('centered-cosine', 'hard-pair', 'blend'), paired):
            scores = np.stack([values[:, labels[gallery] == name].max(axis=1) for name in names], axis=1)
            top = names[np.argsort(-scores, axis=1)[:, :5]]
            ap = ((top == labels[queries, None]) / np.arange(1, 6)).sum(axis=1)
            print(seed, variant, f'known MAP@5={ap[known].mean():.5f}', flush=True)


if __name__ == '__main__':
    main()
