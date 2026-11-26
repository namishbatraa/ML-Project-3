"""Chinese Whispers clustering of query photos + confident-vote cluster attachment (idea from the AnimalCLEF26
open-set re-ID paper), applied on top of the real v13 ranking. Evaluated on Shashank's queries (test-like weights);
thresholds chosen on DEV splits, confirmed on HOLD-OUT splits.
Graph: pairs with same-animal probability p2 (S15 pair model, leak-free OOF) >= tau_cw, top-k neighbours.
Confident photo: best known animal prob >= tau_att and margin over 2nd >= tau_mg (S15 OOF probabilities).
Cluster label: weighted vote of confident members -> c*. Members: c* moved to first place (rest = v13 order).
mode 'new': clusters (size >= 2) with no confident member get new_individual first."""
import warnings; warnings.filterwarnings('ignore')
import sys, pickle, itertools, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
from train_eval import ap
from sbase import D, NEW
HOLD = {'hyena': ['73991', '90131'], 'leopard': ['73991', '8881']}


def chinese_whispers(nodes, edges, T=20, seed=0):
    rng = np.random.default_rng(seed); lab = {n: n for n in nodes}; nb = {n: [] for n in nodes}
    for a, b, w in edges:
        nb[a].append((b, w)); nb[b].append((a, w))
    order = list(nodes)
    for _ in range(T):
        rng.shuffle(order); changed = 0
        for n in order:
            if not nb[n]:
                continue
            s = {}
            for m, w in nb[n]:
                s[lab[m]] = s.get(lab[m], 0) + w
            best = max(s, key=s.get)
            if best != lab[n]:
                lab[n] = best; changed += 1
        if changed == 0:
            break
    return lab


if __name__ == '__main__':
    L, _, D2 = pickle.load(open(f'{D}/pa_s15_s2.pkl', 'rb'))
    L = L[L.split.str.startswith('anc')]
    qv = pickle.load(open(f'{D}/v13val.pkl', 'rb')); W = pickle.load(open(f'{D}/shiftw_A.pkl', 'rb'))
    qv['key'] = [(f'anc|{sp}|{s}', x) for sp, s, x in zip(qv.sp, qv.split, qv.qid)]
    base = {k: (list(r.v13) if r.sp == 'leopard' else list(r.before)) for k, (_, r) in zip(qv.key, qv.iterrows())}
    conf = {}
    for k in qv.key:
        d = D2[k]; kn = sorted(((x, p) for x, p in d.items() if x != NEW), key=lambda t: -t[1]); z = sum(p for _, p in kn) or 1
        b1 = kn[0][1] / z if kn else 0; b2 = kn[1][1] / z if len(kn) > 1 else 0
        conf[k] = (kn[0][0] if kn else None, kn[0][1] if kn else 0, b1 - b2, d.get(NEW, 0))
    tr_ = dict(zip(qv.key, qv.truth)); w = dict(zip(qv.key, W.reindex(qv.index).values)); spl = dict(zip(qv.key, qv.split)); spk = dict(zip(qv.key, qv.sp))
    groups = {s: [k for k in qv.key if k[0] == s] for s in set(k[0] for k in qv.key)}

    def run(tau_cw, k_nn, tau_att, tau_mg, mode):
        out = {}
        for s, ks in groups.items():
            E = L[(L.split == s) & (L.p2 >= tau_cw)]
            E = E.sort_values('p2', ascending=False).groupby('a').head(k_nn)
            lab = chinese_whispers([k[1] for k in ks], list(zip(E.a, E.b, E.p2)))
            cl = {}
            for k in ks:
                cl.setdefault(lab[k[1]], []).append(k)
            for members in cl.values():
                votes = {}
                for k in members:
                    c, p, mg, pn = conf[k]
                    if c is not None and p >= tau_att and mg >= tau_mg and pn < 0.5:
                        votes[c] = votes.get(c, 0) + p
                for k in members:
                    b = base[k]
                    if votes:
                        c = max(votes, key=votes.get); out[k] = ([c] + [x for x in b if x != c])[:5]
                    elif mode == 'new' and len(members) >= 2:
                        out[k] = ([NEW] + [x for x in b if x != NEW])[:5]
                    else:
                        out[k] = b
        return out

    def score(out, sp, part):
        ks = [k for k in qv.key if spk[k] == sp and ((spl[k] in HOLD[sp]) == (part == 'hold'))]
        d = np.array([ap(out[k], tr_[k]) - ap(base[k], tr_[k]) for k in ks]); ww = np.array([w[k] for k in ks])
        ch = np.mean([out[k][0] != base[k][0] for k in ks])
        return np.average(d, weights=ww), ch

    grid = list(itertools.product([0.7, 0.9], [5, 10], [0.6, 0.8, 0.95], [0.2, 0.5], ['keep', 'new']))
    res = {}
    for g in grid:
        out = run(*g); res[g] = {(sp, p): score(out, sp, p) for sp in ['hyena', 'leopard'] for p in ['dev', 'hold']}
    for sp in ['hyena', 'leopard']:
        best = max(res, key=lambda g: res[g][(sp, 'dev')][0])
        top = sorted(res, key=lambda g: -res[g][(sp, 'dev')][0])[:4]
        for g in top:
            print(f'{sp} {g}: dev {res[g][(sp, "dev")][0]:+.4f} | hold {res[g][(sp, "hold")][0]:+.4f} | top-1 changed (hold) {res[g][(sp, "hold")][1]:.3f}', flush=True)
        print(f'  -> {sp} chosen on dev {best}: HOLD-OUT {res[best][(sp, "hold")][0]:+.4f}\n', flush=True)
    pickle.dump(res, open(f'{D}/cw_attach_res.pkl', 'wb'))
