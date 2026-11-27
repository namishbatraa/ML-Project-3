"""Plain NumPy MLP trained on a softmax over each query's candidate list."""
import numpy as np
from scipy.special import expit

from verify_query_rank import blocks


def contextual_features(data):
    x = data['X']
    span = blocks(data)
    counts = np.diff(span)
    known = data['names'] != 'new_individual'
    # Give each row explicit differences from the best known identity. The
    # original features include SIFT, gallery support and image similarities.
    components = np.r_[np.arange(10), np.arange(41, 86, 5), np.arange(94, x.shape[1], 4)]
    components = components[components < x.shape[1]]
    evidence = x[:, components]
    usable = known[:, None] & np.isfinite(evidence)
    maximum = np.maximum.reduceat(np.where(usable, evidence, -np.inf), span[:-1], axis=0)
    maximum[~np.isfinite(maximum)] = np.nan
    relative = evidence - np.repeat(maximum, counts, axis=0)
    relative[~known] = 0
    return np.column_stack([x, relative, np.repeat(np.log1p(counts), counts)]).astype(np.float32)


class FeatureScale:
    def fit(self, x):
        keep = ~np.isnan(x).all(axis=0)
        self.keep = keep
        values = x[:, keep]
        self.mean = np.nanmean(values, axis=0)
        self.std = np.maximum(np.nanstd(values, axis=0), 1e-4)
        self.missing_indicators = np.isnan(values).mean(axis=0) > .015
        return self

    def transform(self, x):
        x = x[:, self.keep]
        missing = np.isnan(x[:, self.missing_indicators])
        scaled = (x - self.mean) / self.std
        return np.column_stack([np.clip(np.nan_to_num(scaled), -6., 6.), missing]).astype(np.float32)


def softmax_by_query(logits, span):
    lengths = np.diff(span)
    upper = np.maximum.reduceat(logits, span[:-1])
    numer = np.exp(logits - np.repeat(upper, lengths))
    denom = np.add.reduceat(numer, span[:-1])
    return numer / np.repeat(denom, lengths)


def reciprocal_rank_gradient(logits, y, span):
    """Pairwise gradient weighted by the MAP@5 effect of swapping ranks."""
    lengths = np.diff(span)
    query = np.repeat(np.arange(len(lengths)), lengths)
    offsets = np.arange(len(logits)) - span[query]
    padded = np.full((len(lengths), lengths.max()), -np.inf, dtype=logits.dtype)
    padded[query, offsets] = logits
    rank = np.argsort(np.argsort(-padded, axis=1, kind='stable'), axis=1, kind='stable')[query, offsets]
    credit = np.where(rank < 5, 1. / (rank + 1), 0.)
    correct = np.flatnonzero(y)
    gap = np.abs(credit - credit[correct][query])
    scale = np.maximum(np.add.reduceat(gap, span[:-1]), 1.)
    derivative = gap * expit(logits - logits[correct][query]) / scale[query]
    derivative[correct] = -np.add.reduceat(derivative, span[:-1])
    return derivative.astype(logits.dtype)


class CandidateMLP:
    """Two fully connected ReLU layers and a shared candidate scoring head."""

    def __init__(self, seed=74, epochs=18, rr_mix=0.):
        self.rng = np.random.default_rng(seed)
        self.epochs = epochs
        self.rr_mix = rr_mix

    def fit(self, data, sample_weight=None):
        x = contextual_features(data)
        self.scaler = FeatureScale().fit(x)
        x = self.scaler.transform(x)
        y = data['y'].astype(np.float32)
        span = blocks(data)
        ids = np.flatnonzero(np.add.reduceat(y, span[:-1]) == 1)
        lengths = np.diff(span)
        weights = np.ones(len(y), dtype=np.float32) if sample_weight is None else sample_weight.astype(np.float32)
        offsets = data.get('offset')
        rng = self.rng
        sizes = (x.shape[1], 64, 32, 1)
        self.layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.layers.extend([rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)])
        momentum = [np.zeros_like(v) for v in self.layers]
        square = [np.zeros_like(v) for v in self.layers]
        step = 0
        self.snapshots = []
        for epoch in range(self.epochs):
            order = rng.permutation(ids)
            for start in range(0, len(order), 128):
                chosen = order[start:start + 128]
                lengths_batch = lengths[chosen]
                rows = np.concatenate([np.arange(span[i], span[i + 1]) for i in chosen])
                packing = np.r_[0, lengths_batch.cumsum()]
                batch = x[rows]
                hidden1, hidden2, logits, dropout1, dropout2 = self.forward(batch, train=True)
                if offsets is not None:
                    logits += offsets[rows]
                probability = softmax_by_query(logits, packing)
                gradient = probability - y[rows]
                if self.rr_mix and epoch >= self.epochs // 3:
                    ranked = reciprocal_rank_gradient(logits, y[rows], packing)
                    gradient = (1 - self.rr_mix) * gradient + self.rr_mix * ranked
                dlogit = (gradient * weights[rows] / weights[span[chosen]].sum())[:, None]
                w1, _, w2, _, w3, _ = self.layers
                d2 = (dlogit @ w3.T) * (hidden2 > 0) * dropout2
                d1 = (d2 @ w2.T) * (hidden1 > 0) * dropout1
                gradients = [batch.T @ d1, d1.sum(0), hidden1.T @ d2, d2.sum(0),
                             hidden2.T @ dlogit, dlogit.sum(0)]
                step += 1
                rate = .0018 if epoch < self.epochs * .65 else .00065
                for i, (p, grad) in enumerate(zip(self.layers, gradients)):
                    if i % 2 == 0:
                        grad += .0006 * p
                    momentum[i] *= .9
                    momentum[i] += .1 * grad
                    square[i] *= .999
                    square[i] += .001 * grad**2
                    p -= (rate / (1 - .9**step)) * momentum[i] / (np.sqrt(square[i] / (1 - .999**step)) + 1e-7)
            if epoch + 1 in {self.epochs - 5, self.epochs - 2, self.epochs}:
                self.snapshots.append([v.copy() for v in self.layers])
        return self

    def forward(self, x, train=False, layers=None):
        w1, b1, w2, b2, w3, b3 = self.layers if layers is None else layers
        h1 = np.maximum(x @ w1 + b1, 0)
        drop1 = (self.rng.random(h1.shape) >= .12).astype(np.float32) / .88 if train else 1.
        h1 *= drop1
        h2 = np.maximum(h1 @ w2 + b2, 0)
        drop2 = (self.rng.random(h2.shape) >= .12).astype(np.float32) / .88 if train else 1.
        h2 *= drop2
        return h1, h2, (h2 @ w3 + b3).ravel(), drop1, drop2

    def predict(self, data):
        x = self.scaler.transform(contextual_features(data))
        span = blocks(data)
        offset = data.get('offset', 0.)
        scores = [softmax_by_query(self.forward(x, layers=layers)[2] + offset, span) for layers in self.snapshots]
        return np.mean(scores, axis=0)
