"""Small, scratch-trained ReLU MLP with identity-grouped early stopping."""
import numpy as np


def packed_softmax(logits, spans):
    lengths = np.diff(spans)
    maxima = np.maximum.reduceat(logits, spans[:-1])
    values = np.exp(logits - np.repeat(maxima, lengths))
    return values / np.repeat(np.add.reduceat(values, spans[:-1]), lengths)


def identity_weights(groups, unseen=None, exponent=.25):
    groups = np.asarray(groups)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = np.clip((np.median(counts) / counts[inverse]) ** exponent, .5, 2.)
    if unseen is None:
        return weights / weights.mean()
    # Mild balancing must not change the known/unseen prior.
    for status in (False, True):
        selected = np.asarray(unseen) == status
        if selected.any():
            weights[selected] /= weights[selected].mean()
    return weights


class GeneralizedMLP:
    def __init__(self, seed=18031, epochs=32, patience=5):
        self.seed, self.epochs, self.patience = seed, epochs, patience
        self.rng = np.random.default_rng(seed)

    def initialize(self, inputs):
        sizes = (inputs, 64, 32, 1)
        self.layers = []
        for index, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            # He for ReLU hidden units; unit-gain fan-in for the linear head.
            scale = np.sqrt((2. if index < 2 else 1.) / a)
            self.layers.extend([self.rng.normal(0, scale, (a, b)).astype(np.float32), np.zeros(b, np.float32)])

    def forward(self, x, training=False):
        w1, b1, w2, b2, w3, b3 = self.layers
        z1 = x @ w1 + b1
        m1 = (self.rng.random(z1.shape) >= .1).astype(np.float32) / .9 if training else 1.
        h1 = np.maximum(z1, 0) * m1
        z2 = h1 @ w2 + b2
        m2 = (self.rng.random(z2.shape) >= .1).astype(np.float32) / .9 if training else 1.
        h2 = np.maximum(z2, 0) * m2
        return (h2 @ w3 + b3).ravel(), (x, z1, h1, m1, z2, h2, m2)

    def gradients(self, cache, derivative):
        x, z1, h1, m1, z2, h2, m2 = cache
        w1, _, w2, _, w3, _ = self.layers
        d = derivative[:, None]
        d2 = (d @ w3.T) * (z2 > 0) * m2
        d1 = (d2 @ w2.T) * (z1 > 0) * m1
        return [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d, d.sum(0)]

    def scale(self, x):
        return np.clip((x - self.mean) / self.std, -8, 8).astype(np.float32)

    def fit(self, cases):
        records = [(i, j) for i, case in enumerate(cases) for j in np.flatnonzero(case.known)]
        if len(records) < 10:
            raise ValueError('Too few known training queries for the MLP')
        groups = np.asarray([cases[i].truth[j] for i, j in records])
        identities = np.unique(groups)
        if len(identities) < 3:
            raise ValueError('At least three known identities needed for grouped stopping')
        shuffled = self.rng.permutation(identities)
        stop_groups = shuffled[:max(1, round(.2 * len(identities)))]
        stop_mask = np.isin(groups, stop_groups)
        fitting = np.flatnonzero(~stop_mask)
        stopping = np.flatnonzero(stop_mask)
        # Compute moments from fitting rows only, without a giant stacked array.
        inputs = cases[0].X.shape[2]
        total, squares, count = np.zeros(inputs), np.zeros(inputs), 0
        for index in fitting:
            i, j = records[index]
            x = cases[i].X[j].astype(np.float64)
            total += x.sum(axis=0)
            squares += (x * x).sum(axis=0)
            count += len(x)
        self.mean = (total / count).astype(np.float32)
        self.std = np.sqrt(np.maximum(squares / count - self.mean.astype(float) ** 2, 1e-6)).astype(np.float32)
        self.initialize(inputs)
        weights = identity_weights(groups[fitting])
        query_weights = np.ones(len(records))
        query_weights[fitting] = weights
        moment = [np.zeros_like(p) for p in self.layers]
        square = [np.zeros_like(p) for p in self.layers]
        best_loss, stale, step = np.inf, 0, 0
        history = []

        def pack(indices):
            rows, targets, lengths = [], [], []
            for index in indices:
                i, j = records[index]
                rows.append(cases[i].X[j])
                targets.append(cases[i].target[j])
                lengths.append(len(cases[i].names))
            spans = np.r_[0, np.cumsum(lengths)]
            return self.scale(np.concatenate(rows)), spans, spans[:-1] + np.asarray(targets)

        for epoch in range(self.epochs):
            shuffled = self.rng.permutation(fitting)
            for start in range(0, len(shuffled), 32):
                chosen = shuffled[start:start + 32]
                x, spans, targets = pack(chosen)
                logits, cache = self.forward(x, training=True)
                derivative = packed_softmax(logits, spans)
                derivative[targets] -= 1
                derivative *= np.repeat(query_weights[chosen], np.diff(spans)) / query_weights[chosen].sum()
                gradients = self.gradients(cache, derivative)
                for index in (0, 2, 4):
                    gradients[index] += .001 * self.layers[index]
                norm = np.sqrt(sum(float(np.sum(g.astype(float) ** 2)) for g in gradients))
                factor = min(1., 5. / max(norm, 1e-12))
                step += 1
                rate = .001 if epoch < 20 else .0004
                for index, (parameter, gradient) in enumerate(zip(self.layers, gradients)):
                    gradient = gradient * factor
                    moment[index] = .9 * moment[index] + .1 * gradient
                    square[index] = .999 * square[index] + .001 * gradient ** 2
                    parameter -= rate * (moment[index] / (1 - .9 ** step)) / (np.sqrt(square[index] / (1 - .999 ** step)) + 1e-7)
            losses = []
            for start in range(0, len(stopping), 32):
                x, spans, targets = pack(stopping[start:start + 32])
                probability = packed_softmax(self.forward(x)[0], spans)
                losses.extend(-np.log(np.maximum(probability[targets], 1e-12)))
            loss = float(np.mean(losses))
            history.append(loss)
            if loss < best_loss - 1e-4:
                best_loss, stale = loss, 0
                best = [p.copy() for p in self.layers]
                best_epoch = epoch + 1
            else:
                stale += 1
            print(f'    MLP epoch {epoch + 1}: grouped stopping CE={loss:.5f}', flush=True)
            if stale >= self.patience:
                break
        self.layers = best
        active1, active2, observed = np.zeros(64), np.zeros(32), 0
        for start in range(0, len(stopping), 32):
            x, _, _ = pack(stopping[start:start + 32])
            _, cache = self.forward(x)
            active1 += (cache[1] > 0).sum(axis=0)
            active2 += (cache[4] > 0).sum(axis=0)
            observed += len(x)
        self.diagnostics = {'best_epoch': best_epoch, 'epochs_run': len(history),
                            'stopping_cross_entropy': history, 'parameters': sum(p.size for p in self.layers),
                            'fitting_identities': int(len(identities) - len(stop_groups)),
                            'stopping_identities': int(len(stop_groups)),
                            'activation': 'relu', 'hidden_initialization': 'He normal',
                            'head_initialization': 'normal std=1/sqrt(fan_in)',
                            'identity_weight_exponent': .25,
                            'stopping_active_fraction_hidden1': float(active1.sum() / (observed * 64)),
                            'stopping_active_fraction_hidden2': float(active2.sum() / (observed * 32)),
                            'stopping_dead_units_hidden1': int((active1 == 0).sum()),
                            'stopping_dead_units_hidden2': int((active2 == 0).sum())}
        return self

    def predict(self, case):
        result = []
        for start in range(0, len(case.queries), 64):
            x = case.X[start:start + 64]
            logits = self.forward(self.scale(x.reshape(-1, x.shape[-1])))[0].reshape(len(x), len(case.names))
            logits -= logits.max(axis=1, keepdims=True)
            probability = np.exp(logits)
            result.append(probability / probability.sum(axis=1, keepdims=True))
        return np.concatenate(result)
