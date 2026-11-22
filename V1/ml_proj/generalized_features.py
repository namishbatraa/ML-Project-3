"""Gallery-only evidence for every identity, using supplied descriptors only."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
from sklearn.decomposition import PCA

from wildlife import normalize

FEATURE_NAMES = (
    'raw_max', 'pca_max', 'metric_max', 'metric_top2', 'metric_top3',
    'raw_centroid', 'metric_centroid', 'metric_logmeanexp',
    'same_view_max', 'other_view_max', 'has_same_view', 'has_other_view',
    'log_gallery_count', 'same_view_fraction', 'impostor_margin',
    'sift_strength', 'sift_ratio', 'sift_support_count', 'sift_cache_fraction',
    'linear_ridge', 'quadratic_ridge', 'weighted_knn_vote',
)
RELATIVE = (0, 1, 2, 5, 6, 7, 14, 15, 19, 20, 21)
ALL_FEATURE_NAMES = FEATURE_NAMES + tuple(f'{FEATURE_NAMES[i]}_relative_best' for i in RELATIVE)
VIEWPOINT_RELATIONS = ('same_side', 'opposite_side', 'same_front_back',
                       'opposite_front_back', 'missing_view')
VIEWPOINT_FEATURE_NAMES = tuple(
    f'{relation}_{stat}' for relation in VIEWPOINT_RELATIONS
    for stat in ('max', 'log_count', 'fraction'))
VIEWPOINT_RELATIVE = RELATIVE + tuple(
    len(FEATURE_NAMES) + 3 * i for i in range(len(VIEWPOINT_RELATIONS)))
VIEWPOINT_BASE_NAMES = FEATURE_NAMES + VIEWPOINT_FEATURE_NAMES
VIEWPOINT_ALL_FEATURE_NAMES = VIEWPOINT_BASE_NAMES + tuple(
    f'{VIEWPOINT_BASE_NAMES[i]}_relative_best' for i in VIEWPOINT_RELATIVE)


def viewpoint_relationships(query_views, gallery_views):
    """Metadata-only masks; diagonal views can share more than one axis.

    Same-side includes exact views. Front/back is a separate axis: for example,
    frontleft -> backleft shares a side but has opposite front/back orientation.
    Up/down are known views without a left/right or front/back assignment.
    Missing query OR gallery metadata is never evidence of matching orientation.
    """
    def axes(views):
        canonical = np.char.lower(np.char.strip(np.asarray(views, dtype=str)))
        for separator in (' ', '_', '-'):
            canonical = np.char.replace(canonical, separator, '')
        missing = np.isin(canonical, ('', 'missing', 'none', 'nan', '<na>', 'unknown'))
        side = np.where(np.isin(canonical, ('left', 'frontleft', 'backleft')), -1,
                        np.where(np.isin(canonical, ('right', 'frontright', 'backright')), 1, 0))
        front_back = np.where(np.isin(canonical, ('front', 'frontleft', 'frontright')), -1,
                              np.where(np.isin(canonical, ('back', 'backleft', 'backright')), 1, 0))
        return side, front_back, missing

    qside, qaxis, qmissing = axes(query_views)
    gside, gaxis, gmissing = axes(gallery_views)
    side_product = qside[:, None] * gside[None, :]
    axis_product = qaxis[:, None] * gaxis[None, :]
    return {'same_side': side_product == 1,
            'opposite_side': side_product == -1,
            'same_front_back': axis_product == 1,
            'opposite_front_back': axis_product == -1,
            'missing_view': qmissing[:, None] | gmissing[None, :]}


def viewpoint_evidence(similarities, relationships):
    """Max cosine and explicit support; zero support differs from zero cosine."""
    evidence = []
    for relation in VIEWPOINT_RELATIONS:
        mask = relationships[relation]
        counts = mask.sum(axis=1)
        best = np.where(counts > 0, np.where(mask, similarities, -np.inf).max(axis=1), 0.)
        evidence.extend((best, np.log1p(counts), counts / similarities.shape[1]))
    return np.column_stack(evidence)


def split_pool(frame, features, pool, seed, mode, unseen=.20):
    """Split training rows only; unknown identities never enter the gallery."""
    rng = np.random.default_rng(seed)
    pool = np.asarray(pool, dtype=int)
    if mode not in ('random', 'burst', 'view'):
        raise ValueError(mode)
    labels = frame.identity.to_numpy()
    views = frame.viewpoint.fillna('missing').to_numpy()
    identities = np.unique(labels[pool])
    count = min(len(identities) - 2, max(1, round(unseen * len(identities))))
    if count < 1:
        raise ValueError('At least three identities are required')
    unknown = set(rng.choice(identities, count, replace=False))
    gallery, queries = [], []
    for identity in identities:
        rows = pool[labels[pool] == identity]
        if identity in unknown:
            queries.extend(rows)
            continue
        if len(rows) == 1:
            gallery.extend(rows)
            continue
        n = min(len(rows) - 1, max(1, round(.25 * len(rows))))
        if mode == 'view':
            choices = [v for v in np.unique(views[rows]) if v != 'missing' and 0 < (views[rows] == v).sum() < len(rows)]
            if choices:
                chosen_view = rng.choice(choices)
                held = rows[views[rows] == chosen_view]
                kept = rows[views[rows] != chosen_view]
                queries.extend(held)
                gallery.extend(kept)
                continue
        if mode in ('burst', 'view'):
            unit = normalize(features[rows])
            anchor = rng.integers(len(rows))
            order = np.argsort(-(unit @ unit[anchor]))
        else:
            order = rng.permutation(len(rows))
        queries.extend(rows[order[:n]])
        gallery.extend(rows[order[n:]])
    gallery, queries = np.sort(gallery), np.sort(queries)
    if np.intersect1d(gallery, queries).size:
        raise AssertionError('Gallery/query overlap')
    return gallery, queries


class SiftEvidence:
    """Reuse only cached geometric measurements, never cached model outputs."""
    def __init__(self, root, image_count):
        paths = sorted((root / 'sift_cache').glob('*.npz'))
        if not paths:
            raise FileNotFoundError('The supplied sift_cache is required; no JPEG fallback is used')
        pairs, values = [], []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                pairs.append(data['pairs'])
                values.append(data['values'])
        pairs, values = np.concatenate(pairs), np.concatenate(values).astype(np.float32)
        key = np.minimum(pairs[:, 0], pairs[:, 1]) * image_count + np.maximum(pairs[:, 0], pairs[:, 1])
        _, unique = np.unique(key, return_index=True)
        pairs, values = pairs[unique], values[unique]
        self.values = np.vstack([np.zeros((1, 8), np.float32), values])
        offsets = np.arange(1, len(pairs) + 1, dtype=np.int32)
        self.index = csr_matrix((np.r_[offsets, offsets],
                               (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                               shape=(image_count, image_count))

    def measure(self, queries, gallery):
        indices = self.index[queries][:, gallery].toarray()
        values = self.values[indices]
        inliers = np.maximum(values[:, :, 4], values[:, :, 5])
        ratio = np.clip(inliers / np.maximum(values[:, :, 2], 1), 0, 1)
        strength = np.log1p(np.maximum(inliers - 5, 0)) * np.sqrt(ratio)
        return strength, ratio, indices > 0


@dataclass
class Case:
    X: np.ndarray
    summary: np.ndarray
    names: np.ndarray
    gallery: np.ndarray
    queries: np.ndarray
    truth: np.ndarray
    target: np.ndarray
    same_view: np.ndarray
    gallery_count: np.ndarray

    @property
    def known(self):
        return self.target >= 0


class GalleryFeatures:
    def __init__(self, viewpoint_features=False):
        self.viewpoint_features = viewpoint_features
        self.feature_names = VIEWPOINT_ALL_FEATURE_NAMES if viewpoint_features else ALL_FEATURE_NAMES
        self.relative_indices = VIEWPOINT_RELATIVE if viewpoint_features else RELATIVE

    def fit(self, features, labels, views, gallery):
        self.gallery = np.asarray(gallery)
        self.labels = np.asarray(labels)[self.gallery]
        self.views = np.asarray(views)[self.gallery]
        self.names = np.unique(self.labels).astype(str)
        self.members = [np.flatnonzero(self.labels == name) for name in self.names]
        self.counts = np.array([len(rows) for rows in self.members])
        self.raw = normalize(features[self.gallery])
        dims = min(256, len(gallery) - 1, features.shape[1])
        self.pca = PCA(n_components=dims, svd_solver='randomized', random_state=8731)
        centered = self.pca.fit_transform(self.raw).astype(np.float32)
        variance = self.pca.explained_variance_
        floor = max(float(np.mean(variance)) * .05, 1e-8)
        self.pca_scale = np.maximum(variance, floor) ** -.15
        self.projected = normalize(centered * self.pca_scale)
        means = np.stack([centered[rows].mean(axis=0) for rows in self.members])
        cls = np.searchsorted(self.names, self.labels)
        residual = centered - means[cls]
        observation_weights = 1 / np.sqrt(self.counts[cls])
        observation_weights /= observation_weights.mean()
        cov = residual.T @ (residual * observation_weights[:, None]) / max(len(centered) - len(self.names), 1)
        eig, vectors = eigh(cov, check_finite=False)
        ridge = max(float(np.trace(cov) / dims) * .5, floor)
        self.metric_transform = vectors / np.sqrt(np.maximum(eig, 0) + ridge)
        self.metric = normalize(centered @ self.metric_transform)
        self.raw_centroids = normalize(np.stack([self.raw[rows].mean(axis=0) for rows in self.members]))
        self.metric_centroids = normalize(np.stack([self.metric[rows].mean(axis=0) for rows in self.members]))
        self.one_hot = np.zeros((len(gallery), len(self.names)), np.float32)
        self.one_hot[np.arange(len(gallery)), cls] = 1
        def ridge_fit(design, alpha):
            weighted = design * observation_weights[:, None]
            gram = design.T @ weighted
            gram.flat[::len(gram) + 1] += alpha
            return cho_solve(cho_factor(gram, check_finite=False), weighted.T @ self.one_hot, check_finite=False)
        self.linear_ridge = ridge_fit(self.metric, 1.)
        self.quadratic_ridge = ridge_fit(np.column_stack([self.metric, self.metric ** 2]), 3.)
        self.vote_weights = observation_weights
        self.impostor = np.empty(len(gallery), np.float32)
        for start in range(0, len(gallery), 128):
            end = min(start + 128, len(gallery))
            score = self.metric[start:end] @ self.metric.T
            score[self.labels[start:end, None] == self.labels[None, :]] = -1
            self.impostor[start:end] = score.max(axis=1)
        return self

    def transform(self, features, labels, views, queries, sift):
        queries = np.asarray(queries)
        if np.intersect1d(self.gallery, queries).size:
            raise ValueError('Query images must be excluded from all gallery fitting')
        blocks, same_parts = [], []
        for start in range(0, len(queries), 128):
            selected = queries[start:start + 128]
            raw = normalize(features[selected])
            projected = self.pca.transform(raw).astype(np.float32)
            metric = normalize(projected @ self.metric_transform)
            r = raw @ self.raw.T
            p = normalize(projected * self.pca_scale) @ self.projected.T
            m = metric @ self.metric.T
            raw_proto = raw @ self.raw_centroids.T
            metric_proto = metric @ self.metric_centroids.T
            linear_ridge = metric @ self.linear_ridge
            quadratic_ridge = np.column_stack([metric, metric ** 2]) @ self.quadratic_ridge
            nearest = np.argsort(-m, axis=1)[:, :min(20, m.shape[1])]
            affinity = np.take_along_axis(m, nearest, axis=1)
            votes = np.exp(20 * (affinity - affinity[:, :1])) * self.vote_weights[nearest]
            votes /= votes.sum(axis=1, keepdims=True)
            knn = (self.one_hot[nearest] * votes[:, :, None]).sum(axis=1)
            strength, ratio, cached = sift.measure(selected, self.gallery)
            qview = np.asarray(views)[selected]
            relationships = viewpoint_relationships(qview, self.views) if self.viewpoint_features else None
            evidence, same_flags = [], []
            for col, rows in enumerate(self.members):
                similarities = m[:, rows]
                ordered = np.sort(similarities, axis=1)[:, ::-1]
                same = ((qview[:, None] == self.views[rows]) & (qview[:, None] != 'missing'))
                other = ((qview[:, None] != self.views[rows]) & (qview[:, None] != 'missing') &
                         (self.views[rows][None, :] != 'missing'))
                has_same, has_other = same.any(axis=1), other.any(axis=1)
                same_best = np.where(has_same, np.where(same, similarities, -1).max(axis=1), 0)
                other_best = np.where(has_other, np.where(other, similarities, -1).max(axis=1), 0)
                identity_evidence = np.column_stack([
                    r[:, rows].max(axis=1), p[:, rows].max(axis=1), ordered[:, 0],
                    ordered[:, :2].mean(axis=1), ordered[:, :3].mean(axis=1),
                    raw_proto[:, col], metric_proto[:, col],
                    (logsumexp(20 * similarities, axis=1) - np.log(len(rows))) / 20,
                    same_best, other_best, has_same, has_other,
                    np.full(len(selected), np.log1p(len(rows))), same.mean(axis=1),
                    (similarities - self.impostor[rows]).max(axis=1),
                    strength[:, rows].max(axis=1), ratio[:, rows].max(axis=1),
                    np.log1p((strength[:, rows] > 1).sum(axis=1)), cached[:, rows].mean(axis=1),
                    linear_ridge[:, col], quadratic_ridge[:, col], knn[:, col],
                ])
                if relationships is not None:
                    view_evidence = viewpoint_evidence(
                        similarities, {name: mask[:, rows] for name, mask in relationships.items()})
                    identity_evidence = np.column_stack([identity_evidence, view_evidence])
                evidence.append(identity_evidence)
                same_flags.append(has_same)
            values = np.stack(evidence, axis=1).astype(np.float32)
            relative = (values[:, :, self.relative_indices] -
                        values[:, :, self.relative_indices].max(axis=1, keepdims=True))
            blocks.append(np.concatenate([values, relative], axis=2))
            same_parts.append(np.stack(same_flags, axis=1))
        X = np.concatenate(blocks)
        summary = []
        # Keep novelty-detector inputs identical between feature variants. This
        # experiment changes identity ranking, not unseen-animal calibration.
        for col in RELATIVE:
            ordered = np.sort(X[:, :, col], axis=1)[:, ::-1]
            summary.extend([ordered[:, 0], ordered[:, 1], ordered[:, 0] - ordered[:, 1], ordered[:, :5].mean(axis=1)])
        summary.extend([np.full(len(queries), np.log1p(len(self.names))),
                        np.full(len(queries), np.log1p(len(self.gallery))),
                        (np.asarray(views)[queries] == 'missing').astype(float)])
        truth = np.asarray(labels)[queries].astype(str)
        lookup = {name: i for i, name in enumerate(self.names)}
        target = np.array([lookup.get(name, -1) for name in truth])
        same = np.concatenate(same_parts)
        true_same = np.zeros(len(queries), bool)
        known = target >= 0
        true_same[known] = same[np.flatnonzero(known), target[known]]
        counts = np.zeros(len(queries), int)
        counts[known] = self.counts[target[known]]
        if not np.isfinite(X).all() or not np.isfinite(summary).all():
            raise ValueError('Nonfinite gallery features')
        return Case(X, np.column_stack(summary).astype(np.float32), self.names, self.gallery,
                    queries, truth, target, true_same, counts)
