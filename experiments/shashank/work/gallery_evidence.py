"""Extract per-identity evidence from calibrated image-to-gallery pairs."""
import numpy as np

from verify_query_rank import blocks


def gallery_channels(evidence, gallery, queries):
    classifier = evidence.fit_pair_classifier(gallery)
    scores = evidence.white[np.ix_(evidence.local[queries], evidence.local[gallery])]
    indices = evidence.evidence_index[queries][:, gallery].tocsr()
    nearest = np.argpartition(-scores, 15, axis=1)[:, :15]
    # Use the nearest pairs even where too few SIFT points survived.
    optional = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(optional, nearest, True, axis=1)
    optional[indices.nonzero()] = True
    rows, cols = np.where(optional)
    values = evidence.values[np.asarray(indices[rows, cols]).ravel()]
    pair_features = evidence.describe(queries[rows], gallery[cols], values)
    probs = classifier.predict_proba(pair_features)[:, 1]
    pair_scores = np.zeros(scores.shape, dtype=np.float32)
    pair_scores[rows, cols] = probs
    # A large inlier count alone can come from the camera background.
    # Favor high inlier ratios and check support against global similarity.
    local_strength = np.zeros_like(pair_scores)
    inliers = np.maximum(values[:, 4], values[:, 5])
    local_strength[rows, cols] = np.log1p(np.maximum(inliers - 5, 0)) * np.sqrt(
        np.clip(inliers / np.maximum(1, values[:, 2]), 0, 1))
    labels = evidence.labels[gallery]
    identities = np.unique(labels)
    channels = []
    for identity in identities:
        selected = labels == identity
        pairs = pair_scores[:, selected]
        top = np.sort(pairs, axis=1)[:, -2:]
        channels.append(np.column_stack([
            top[:, -1], top.mean(axis=1), (pairs >= .85).sum(axis=1),
            local_strength[:, selected].max(axis=1),
            (pairs * np.maximum(scores[:, selected], 0)).max(axis=1),
        ]))
    return identities, np.stack(channels, axis=1).astype(np.float32)


def append_gallery_channels(data, identities, scores):
    bounds = blocks(data)
    lookup = {label: index for index, label in enumerate(identities)}
    order = np.sort(scores, axis=1)
    best = order[:, -1]
    gap = best - order[:, -2]
    features = []
    for k, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        ids = np.array([lookup.get(label, -1) for label in data['names'][lo:hi]])
        current = scores[k, np.maximum(ids, 0)].copy()
        current[ids < 0] = 0
        group = np.stack([current, np.broadcast_to(best[k], current.shape),
                          np.broadcast_to(gap[k], current.shape), current - best[k]], axis=-1)
        features.append(group.reshape(len(ids), -1))
    return {**data, 'X': np.column_stack([data['X'], np.concatenate(features)])}
