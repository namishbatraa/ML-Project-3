"""Scratch fully connected known/new listwise model using existing evidence."""
import numpy as np
from generalized_mlp import GeneralizedMLP, identity_weights, packed_softmax


class JointMLP:
    def __init__(self, epochs=40, patience=6):
        self.epochs, self.patience = epochs, patience
        self.rng = np.random.default_rng(47191)
        self.identity = GeneralizedMLP(seed=47191)
        self.novelty = GeneralizedMLP(seed=47197)

    @staticmethod
    def query_features(case):
        # Summary contains observed evidence only, not query target or truth.
        # Drop absolute gallery counts to reduce episode-size dependence.
        return np.column_stack([case.summary[:, :-3], case.summary[:, -1]])

    def fit(self, cases):
        records = [(i, j) for i, c in enumerate(cases) for j in range(len(c.queries))]
        groups = np.array([cases[i].truth[j] for i, j in records])
        unseen = np.array([not cases[i].known[j] for i, j in records])
        identities = np.unique(groups)
        if len(identities) < 5 or len(np.unique(unseen)) != 2:
            raise ValueError('Joint training requires multiple identities and known/unseen queries')
        # One fixed grouped partition; fail rather than silently using query-level stopping.
        stop_ids = self.rng.permutation(identities)[:max(1, round(.2 * len(identities))) ]
        fitting = np.flatnonzero(~np.isin(groups, stop_ids))
        stopping = np.flatnonzero(np.isin(groups, stop_ids))
        for subset in (fitting, stopping):
            if len(np.unique(unseen[subset])) != 2:
                raise ValueError('Grouped partition lacks known or unseen queries')
        summaries = [self.query_features(c) for c in cases]
        total = np.zeros(cases[0].X.shape[-1], dtype=np.float64)
        squares = total.copy()
        count = 0
        qrows = []
        for index in fitting:
            i, j = records[index]
            x = cases[i].X[j].astype(np.float64)
            total += x.sum(0)
            squares += (x*x).sum(0)
            count += len(x)
            qrows.append(summaries[i][j])
        self.identity.mean = (total/count).astype(np.float32)
        self.identity.std = np.sqrt(np.maximum(squares/count - (total/count)**2, 1e-6)).astype(np.float32)
        qrows = np.asarray(qrows, dtype=np.float64)
        self.novelty.mean = qrows.mean(0).astype(np.float32)
        self.novelty.std = np.maximum(qrows.std(0), .001).astype(np.float32)
        self.identity.initialize(len(total))
        self.novelty.initialize(qrows.shape[1])
        parameters = self.identity.layers + self.novelty.layers
        moment = [np.zeros_like(p) for p in parameters]
        square = [np.zeros_like(p) for p in parameters]
        weights = np.ones(len(records))
        weights[fitting] = identity_weights(groups[fitting], unseen[fitting])

        def pack(indices, training=False):
            xs, qs, lengths, targets = [], [], [], []
            for index in indices:
                i, j = records[index]
                n = len(cases[i].names)
                xs.append(cases[i].X[j]); qs.append(summaries[i][j]); lengths.append(n)
                targets.append(int(cases[i].target[j]) if cases[i].known[j] else n)
            spans = np.r_[0, np.cumsum(np.array(lengths) + 1)]
            novel_positions = spans[1:] - 1
            known_mask = np.ones(spans[-1], dtype=bool)
            known_mask[novel_positions] = False
            known_logits, kc = self.identity.forward(self.identity.scale(np.concatenate(xs)), training)
            novel_logits, nc = self.novelty.forward(self.novelty.scale(np.asarray(qs)), training)
            logits = np.empty(spans[-1], dtype=np.float32)
            # log-mean-exp competition avoids an automatic count penalty on new
            # identities when an episode contains more gallery candidates.
            logits[known_mask] = known_logits - np.repeat(np.log(lengths), lengths)
            logits[novel_positions] = novel_logits
            p = packed_softmax(logits, spans)
            return p, spans, spans[:-1] + targets, known_mask, novel_positions, kc, nc

        best_loss, stale, step = np.inf, 0, 0
        history = []
        for epoch in range(self.epochs):
            shuffled = self.rng.permutation(fitting)
            for start in range(0, len(shuffled), 32):
                chosen = shuffled[start:start+32]
                p, spans, targets, mask, positions, kc, nc = pack(chosen, True)
                p[targets] -= 1
                p *= np.repeat(weights[chosen], np.diff(spans)) / weights[chosen].sum()
                gradients = self.identity.gradients(kc, p[mask]) + self.novelty.gradients(nc, p[positions])
                for index in (0, 2, 4, 6, 8, 10):
                    gradients[index] += .001 * parameters[index]
                norm = np.sqrt(sum(float(np.sum(g.astype(float)**2)) for g in gradients))
                step += 1
                for k, (param, grad) in enumerate(zip(parameters, gradients)):
                    grad = grad * min(1., 5/max(norm, 1e-12))
                    moment[k] = .9*moment[k] + .1*grad
                    square[k] = .999*square[k] + .001*grad**2
                    rate = .001 if epoch < 25 else .0004
                    param -= rate*(moment[k]/(1-.9**step))/(np.sqrt(square[k]/(1-.999**step))+1e-7)
            losses = []
            for start in range(0, len(stopping), 32):
                p, _, targets, *_ = pack(stopping[start:start+32])
                losses.extend(-np.log(np.maximum(p[targets], 1e-12)))
            loss = float(np.mean(losses))
            if not np.isfinite(loss):
                raise ValueError('Nonfinite joint stopping loss')
            history.append(loss)
            if loss < best_loss - 1e-4:
                best_loss, stale, best_epoch = loss, 0, epoch+1
                best = [p.copy() for p in parameters]
            else:
                stale += 1
            print(f'    Joint epoch {epoch+1}: grouped CE={loss:.5f}', flush=True)
            if stale >= self.patience:
                break
        self.identity.layers, self.novelty.layers = best[:6], best[6:]
        self.diagnostics = {'best_epoch': best_epoch, 'epochs_run': len(history),
            'stopping_cross_entropy': history, 'fitting_identities': len(identities)-len(stop_ids),
            'stopping_identities': len(stop_ids), 'activation': 'ReLU', 'initialization': 'He hidden, fan-in linear head',
            'dropout': .1, 'l2': .001, 'parameters': sum(p.size for p in best),
            'fitting_unseen_fraction': float(unseen[fitting].mean()),
            'stopping_unseen_fraction': float(unseen[stopping].mean())}
        return self

    def predict(self, case):
        output = []
        summary = self.query_features(case)
        for start in range(0, len(case.queries), 64):
            x = case.X[start:start+64]
            scores = self.identity.forward(self.identity.scale(x.reshape(-1, x.shape[-1])))[0].reshape(x.shape[:2])
            new = self.novelty.forward(self.novelty.scale(summary[start:start+64]))[0]
            logits = np.column_stack([scores - np.log(len(case.names)), new])
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(axis=1, keepdims=True)
            output.append(p)
        result = np.concatenate(output)
        if not np.isfinite(result).all() or not np.allclose(result.sum(1), 1, atol=1e-5):
            raise ValueError('Invalid joint probabilities')
        return result
