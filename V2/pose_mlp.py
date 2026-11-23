"""Gallery-only MLP trained with same-identity cross-view feature interpolation."""
import numpy as np
from scipy.linalg import eigh
from sklearn.neural_network import MLPClassifier
from sklearn.utils.extmath import randomized_svd

from appearance_stress import stress_split
from identity_likelihood import viewpoint_groups
from wildlife import ROOT, load, normalize


def pose_mlp(features, gallery, queries, labels, viewpoints):
    g = normalize(features[gallery])
    q = normalize(features[queries])
    names, classes = np.unique(labels[gallery], return_inverse=True)
    views = viewpoint_groups(viewpoints[gallery])
    mean = g.mean(axis=0)
    g -= mean
    q -= mean
    # Fit the linear front end only on this simulated gallery.
    _, s, vt = randomized_svd(g, n_components=min(416, len(g) - 1), n_iter=4, random_state=30)
    scale = np.maximum(s, np.median(s) * .5) ** .35
    projection = (vt / scale[:, None]).T
    g, q = g @ projection, q @ projection
    residual = g.copy()
    for c in range(len(names)):
        mask = classes == c
        residual[mask] -= g[mask].mean(axis=0)
    cov = residual.T @ residual / len(g)
    eig, basis = eigh(cov, check_finite=False)
    whiten = basis / np.sqrt(np.maximum(eig, 0) + eig.mean())
    g, q = normalize(g @ whiten), normalize(q @ whiten)
    training_input_scale = np.sqrt(g.shape[1]) * .55
    g *= training_input_scale
    q *= training_input_scale
    # Start with real galleries. Add only same-animal interpolations, with a
    # preference for endpoints that depict different sides of the animal.
    rng = np.random.default_rng(33043)
    by_id = [np.flatnonzero(classes == i) for i in range(len(names))]
    partners = []
    for i, c in enumerate(classes):
        options = by_id[c]
        opposite = options[views[options] != views[i]]
        partners.append(opposite if len(opposite) else options)

    clf = MLPClassifier(hidden_layer_sizes=(192,), activation='relu', batch_size=192,
                        learning_rate_init=.002, alpha=.025, solver='adam',
                        max_iter=1, shuffle=False, random_state=333)
    # Mild class balancing keeps densely photographed individuals from
    # overwhelming the rare classes in the original training gallery.
    weights = np.bincount(classes)[classes].astype(float) ** -.45
    weights /= weights.sum()
    indices = np.arange(len(g))
    for epoch in range(38):
        a = rng.choice(len(g), size=max(len(g) // 2, 250), replace=True, p=weights)
        b = np.array([rng.choice(partners[i]) for i in a])
        fraction = rng.uniform(.23, .47, size=len(a)).astype(np.float32)[:, None]
        mixed = g[a] * (1 - fraction) + g[b] * fraction
        X = np.vstack([g, mixed])
        y = np.concatenate([classes, classes[a]])
        order = rng.permutation(len(X))
        clf.partial_fit(X[order], y[order], classes=np.arange(len(names)))
        if epoch == 23:
            # Step down Adam's current rate after learning the appearance basis.
            clf._optimizer.learning_rate_init *= .55

    def hidden(x):
        return np.maximum(x @ clf.coefs_[0] + clf.intercepts_[0], 0)

    hg, hq = hidden(g), hidden(q)
    logits = hq @ clf.coefs_[1] + clf.intercepts_[1]
    depriored = logits - .35 * np.log1p(np.bincount(classes))
    similarity = normalize(hq - hg.mean(0)) @ normalize(hg - hg.mean(0)).T
    identity = np.stack([similarity[:, ix].max(axis=1) for ix in by_id], axis=1)
    regular = normalize(q) @ normalize(g).T
    baseline = np.stack([regular[:, ix].max(axis=1) for ix in by_id], axis=1)
    return names.astype(str), np.stack([depriored, identity], axis=2).astype(np.float32), baseline


def main():
    train, _, frame, features = load()
    raw = np.load(ROOT / 'cosine.npy', mmap_mode='r')
    labels = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    for seed in (44291, 51901):
        gallery, queries = stress_split(train, 'leopard', raw, seed=seed)
        names, scores, baseline = pose_mlp(features, gallery, queries, labels, views)
        known = np.isin(labels[queries], names)
        same = (labels[queries, None] == labels[gallery]) & (views[queries, None] == views[gallery])
        cross = known & ~same.any(axis=1)
        normalized = lambda a: (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 1e-8)
        for name, score in [('linear', baseline), ('mlp', scores[:,:,0]), ('embedding', scores[:,:,1]),
                            ('ensemble', normalized(baseline) + .35 * normalized(scores[:,:,0]) + .15 * normalized(scores[:,:,1]))]:
            top = names[np.argsort(-score, axis=1)[:, :5]]
            ap = ((top == labels[queries, None]) / np.arange(1, 6)).sum(axis=1)
            print(seed, name, f'known={ap[known].mean():.5f}', f'different-view={ap[cross].mean():.5f}', flush=True)
        np.savez_compressed(ROOT / f'pose_mlp_probe_{seed}.npz', identities=names, scores=scores, baseline=baseline)


if __name__ == '__main__':
    main()
