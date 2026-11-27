"""Local supervised kernel discrimination among rival named catalog animals."""
import json

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from gallery_metric_modes import gallery_space
from sift_query_links import catalog_split
from v5_model_evaluation import compare_predictions, reference_archives
from wildlife import ROOT, load, normalize

NOVEL = 'new_individual'
STRESS = {'73991', '8881', '69761'}


def local_scores(gg, qg, exemplar_groups, rivals, drop_first):
    samples = []
    owners = []
    for j, animal in enumerate(rivals):
        photos = exemplar_groups[animal]
        nearest = photos[np.argsort(-qg[photos], kind='stable')[:9]]
        if len(nearest) > 1 and drop_first:
            nearest = nearest[1:]
        nearest = nearest[:8]
        samples.extend(nearest)
        owners.extend([j] * len(nearest))
    owners = np.asarray(owners)
    samples = np.asarray(samples)
    counts = np.bincount(owners)
    target = np.eye(len(rivals))[owners]
    cov = gg[np.ix_(samples, samples)]
    probe = qg[samples]
    # The two positive semidefinite kernels emphasize different local distance ranges.
    gram = .5 * ((1 + cov) / 2) ** 3 + .5 * np.exp(3.5 * (cov - 1))
    response = .5 * ((1 + probe) / 2) ** 3 + .5 * np.exp(3.5 * (probe - 1))
    gram = gram.astype(float)
    gram.flat[::len(gram) + 1] += .15 * np.sqrt(counts[owners])
    coeff = solve(gram, response, assume_a='pos', check_finite=False)
    return coeff @ target


def episode_features(x, gallery, query, orders, labels):
    names, classes = np.unique(labels, return_inverse=True)
    g, q = gallery_space(x, gallery, query, classes)
    raw = normalize(x[gallery])
    center = raw.mean(0)
    gr, qr = normalize(raw - center), normalize(normalize(x[query]) - center)
    gg = .65 * (g @ g.T) + .35 * (gr @ gr.T)
    qg = .65 * (q @ g.T) + .35 * (qr @ gr.T)
    members = [np.flatnonzero(classes == c) for c in range(len(names))]
    nearest = np.stack([qg[:, photos].max(1) for photos in members], axis=1)
    rivals = np.argsort(-nearest, axis=1, kind='stable')[:, :6]
    ix_list, evidence = [], []
    for i, order in enumerate(orders):
        slots = [k for k, animal in enumerate(order) if animal != NOVEL]
        n = len(slots)
        named = np.searchsorted(names, order[slots])
        assert np.array_equal(names[named], order[slots])
        choices = list(dict.fromkeys([*named, *rivals[i]]))
        ridge = local_scores(gg, qg[i], members, choices, False)[:n]
        erased = local_scores(gg, qg[i], members, choices, True)[:n]
        scores = np.column_stack([nearest[i, named], ridge, erased])
        for j in range(1, n):
            left, right = j - 1, j
            diff = scores[right] - scores[left]
            feats = [*diff, *scores[left], *scores[right], np.log1p(len(members[named[left]])),
                     np.log1p(len(members[named[right]])), slots[left], slots[right]]
            ix_list.append((i, slots[left], slots[right]))
            evidence.append(feats)
    return np.asarray(ix_list), np.asarray(evidence)


def evaluate_kernel(data):
    train, test, frame, x = load()
    ref = reference_archives()['tail']
    cases = []
    for (species, seed), rows in pd.DataFrame({'sp':ref['sp'], 'seed':ref['split']}).groupby(['sp','seed']).indices.items():
        if species == 'hyena' and int(seed) == 90131:
            # The archived head used 25 extra gallery photos in this episode.
            continue
        g, q = catalog_split(train, frame, species, int(seed))
        qr = ref['qidx'][rows]
        assert np.array_equal(np.sort(qr), np.sort(q)) and not np.intersect1d(qr,g).size
        cases.append((species, str(seed), rows, qr, g, ref['predictions'][rows]))
    sub = pd.read_csv(ROOT / 'submission_v4_leopard_tail.csv')
    official = np.array(sub.predictions.str.split().tolist(), dtype=str)
    assert np.array_equal(sub.id, test.id)
    for species in test.species.unique():
        g, q = catalog_split(train, frame, species, 'test')
        rows = q - len(train)
        assert np.array_equal(sub.id.to_numpy()[rows],frame.id.to_numpy()[q])
        cases.append((species, 'test', rows, q, g, official[rows]))
    records, matrices = [], []
    for species, seed, rows, q, g, order in cases:
        ix, features = episode_features(x, g, q, order, train.identity.to_numpy()[g])
        i,a,b = ix.T
        block = pd.DataFrame(dict(species=species,seed=seed,row=rows[i],left=a,right=b,
                                  first=order[i,a],second=order[i,b]))
        key = 'v7_hyena_head_' + ('official' if seed == 'test' else 'oof') + '.npz'
        if key not in data:
            path = ROOT / key
            if not path.exists():
                raise FileNotFoundError(key)
            with np.load(path) as p:
                data[key] = pd.Series(p['pc'], index=pd.MultiIndex.from_arrays([p['cand_qi'],p['cand']]))
                if seed == 'test':
                    data['test_key'] = dict(zip(p['qid'], p['qi']))
        qi = (np.array([data['test_key'][t] for t in sub.id.to_numpy()[rows[i]]]) if seed == 'test' else ref['qi'][rows[i]])
        def prob(col):
            return data[key].reindex(pd.MultiIndex.from_arrays([qi,block[col]])).fillna(.0001).to_numpy().clip(.0001,.9999)
        p1, p2 = prob('first'), prob('second')
        features = np.c_[features, np.log(p2/p1), np.log(p1), np.log(p2)]
        records.append(block)
        matrices.append(features)
        print(species,seed,len(rows),flush=True)
    pairs = pd.concat(records, ignore_index=True)
    xpair = np.vstack(matrices)
    official_mask = pairs.seed.eq('test').to_numpy()
    rr = pairs.row.to_numpy()
    truth = np.full(len(pairs),'',dtype='U64')
    truth[~official_mask] = ref['truth'][rr[~official_mask]]
    eligible = (truth == pairs['first']) | (truth == pairs['second'])
    y = (truth == pairs['second']).astype(int)
    animal = np.full(len(pairs),'',dtype='U64')
    animal[~official_mask] = ref['identity'][rr[~official_mask]]
    groups = sorted(np.unique(animal[~official_mask]))
    rng = np.random.default_rng(201187)
    rng.shuffle(groups)
    assigned = {name:i%5 for i,name in enumerate(groups)}
    fold = np.array([assigned.get(v,-1) for v in animal])
    p = np.zeros(len(pairs))
    pc = np.zeros(len(pairs))
    for (species,seed,outer), rows in pairs.assign(fold=fold).groupby(['species','seed','fold']).indices.items():
        fit = (eligible & pairs.species.eq(species) & ~pairs.seed.isin(STRESS | {seed,'test'}) & (fold != outer)).to_numpy()
        ids = ref['qid'][rr[fit]]
        weights = pd.Series(ids).map(pd.Series(ids).value_counts()).rdiv(1).to_numpy()
        weights /= weights.mean()
        for target, cols in ((p,np.arange(xpair.shape[1])), (pc,np.r_[9:16])):
            # Baseline-only control has gallery size, rank and production posterior.
            feat = xpair[:,cols]
            scale = StandardScaler().fit(feat[fit], sample_weight=weights)
            learner = LogisticRegression(C=.15,max_iter=200).fit(scale.transform(feat[fit]).clip(-8,8),y[fit],sample_weight=weights)
            target[rows] = learner.predict_proba(scale.transform(feat[rows]).clip(-8,8))[:,1]
    # Promote only when both local classifiers prefer the challenger, and the
    # incremental features raise its calibrated probability beyond the control.
    take = (p > .70) & (p-pc > .08) & (xpair[:,1] > 0) & (xpair[:,2] > 0)
    before = ref['predictions'].copy()
    after = official.copy()
    chosen = pairs[take].assign(priority=(p[take]-.5)*(1/(1+pairs.left[take])-1/(1+pairs.right[take])))
    for (_,seed,row), rows in chosen.groupby(['species','seed','row']):
        item = rows.loc[rows.priority.idxmax()]
        matrix = after if seed == 'test' else before
        matrix[row,[item.left,item.right]] = matrix[row,[item.right,item.left]]
    np.savez_compressed(ROOT/'v7_local_kernel_oof.npz',qi=ref['qi'],predictions=before)
    report = compare_predictions(dict(qi=ref['qi'],predictions=before),anchor='tail')
    (ROOT/'v7_local_kernel_results.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(ROOT/'v7_local_kernel_official.npz',id=sub.id.to_numpy(str),predictions=after)
    return report['comparisons']['tail']['pooled_test_weighted']


if __name__ == '__main__':
    print(evaluate_kernel({}))
