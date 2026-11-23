"""Retrieve animals with photo-level verification and view-conditioned impostor scales."""
import argparse

import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from catalog_counterfactual import SECONDARY
from episodic_gallery import EPISODES, FOLDER as EPISODIC
from gallery_metric_modes import TEST_LIKE_SEED
from identity_likelihood import viewpoint_groups
from listwise_mlp import FeatureScale
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from verify_query_rank import PairEvidence
from wildlife import ROOT, load


CACHE = ROOT / 'gallery_match_probability_cache'
POOLED = '__all__'


def matrices(extractor, a, b):
    return (np.asarray(extractor.raw[np.ix_(a, b)], dtype=np.float32),
            np.asarray(extractor.white[np.ix_(extractor.local[a], extractor.local[b])], dtype=np.float32))


def reduced(matrix, starts):
    return np.maximum.reduceat(matrix, starts, axis=1)


def profile(score, views, classes, starts):
    """Measure each gallery photo against distinct impostor animals."""
    n_class = len(starts)
    modes = {name: views == name for name in np.unique(views) if (views == name).sum() > 45}
    modes[POOLED] = np.ones(len(views), dtype=bool)
    baselines = {}
    rows = np.arange(len(views))
    identity = np.eye(n_class, dtype=bool)[classes]
    for name, mask in modes.items():
        seen = np.bincount(classes[mask], minlength=n_class) > 0
        distribution = reduced(np.where(mask[None, :], score, -2.), starts)
        genuine = distribution[rows, classes]
        valid = seen[None, :] & ~identity
        impostor = np.where(valid, distribution, np.nan)
        q = np.nanquantile(impostor, [.65, .88, .975], axis=1).astype(np.float32)
        baselines[name] = (q, genuine)
    pooled, _ = baselines[POOLED]
    anchors = []
    poses = list(baselines)
    for name in poses:
        q, genuine = baselines[name]
        if name != POOLED:
            strength = np.count_nonzero(modes[name]) / (np.count_nonzero(modes[name]) + 135.)
            q = strength * q + (1 - strength) * pooled
        anchors.append(np.stack([q[0], q[1], q[2], genuine], axis=1))
    return poses, np.stack(anchors)


def view_slots(view, catalog):
    slots = {name: j for j, name in enumerate(catalog)}
    return np.array([slots.get(name, slots[POOLED]) for name in view])


def tail_score(score, null):
    return np.clip((score - null[..., 2]) / np.maximum(null[..., 2] - null[..., 1], .045), -9., 9.)


def normalize_channel(score, null):
    scaled = tail_score(score, null)
    return .5 * score + .5 * scaled / 4.


def local_rows(extractor, raw, white, profiles, qviews, gviews, source, gallery, row, col, anchors):
    joint = np.asarray(extractor.evidence_index[source[row], gallery[col]]).ravel()
    sift = extractor.values[joint]
    one = raw[row, col]
    other = white[row, col]
    neutral_raw, neutral_white = [tensor[slots[row], col] for slots, tensor in profiles]
    rr = tail_score(one, neutral_raw)
    ww = tail_score(other, neutral_white)
    log_count = np.log1p(anchors[col])
    return np.column_stack([
        one, other, rr, ww, (rr + ww) * .5, rr - ww,
        one - neutral_raw[:, 0], other - neutral_white[:, 0],
        one - neutral_raw[:, 3], other - neutral_white[:, 3],
        qviews[row] == gviews[col], qviews[row] == 'missing', gviews[col] == 'missing', log_count,
        np.log1p(sift[:, :6]), sift[:, 6], sift[:, 4] / np.maximum(1, sift[:, 2]),
    ]).astype(np.float32)


def fit_models(extractor, gallery, raw, white, classes, views, stats):
    # Pick impostors that would actually enter a shortlist and learn from
    # both nearby and differently posed sightings of each known animal.
    rng = np.random.default_rng(29117)
    size = np.bincount(classes)[classes]
    profiles = [(view_slots(views, names), table) for names, table in stats]
    same = classes[:, None] == classes[None, :]
    exclusions = np.eye(len(gallery), dtype=bool)
    positives = np.where(same & ~exclusions, white, -2.)
    nearest = np.argpartition(-positives, 3, axis=1)[:, :4]
    difficult = np.where(same & (views[:, None] != views), white, -2.)
    cross = np.argpartition(-difficult, 3, axis=1)[:, :4]
    hard_candidates = np.zeros(raw.shape, dtype=bool)
    for values in (raw, white):
        best = np.argpartition(-np.where(~same, values, -3.), 6, axis=1)[:, :7]
        np.put_along_axis(hard_candidates, best, True, axis=1)
    for values, (slots, table) in zip((raw, white), profiles):
        for v in np.unique(slots):
            q = np.flatnonzero(slots == v)
            adjusted = normalize_channel(values[q], table[v][None, :, :])
            best = np.argpartition(-np.where(~same[q], adjusted, -3.), 6, axis=1)[:, :7]
            hard_candidates[q[:, None], best] = True
    relative = rng.random(hard_candidates.shape, dtype=np.float32)
    always = np.argpartition(-np.where(~same, white, -3.), 1, axis=1)[:, :2]
    negative = np.argpartition(np.where(hard_candidates, relative, 2.), 7, axis=1)[:, :8]
    query = np.column_stack([nearest, cross, always, negative])
    used = np.zeros(raw.shape, dtype=bool)
    np.put_along_axis(used, query, True, axis=1)
    chosen = np.zeros(raw.shape, dtype=bool)
    np.put_along_axis(chosen, np.column_stack([nearest, cross]), True, axis=1)
    used &= (~same) | (chosen & (positives > -2))
    rows, cols = np.where(used & ~exclusions)
    x = local_rows(extractor, raw, white, profiles, views, views, gallery, gallery, rows, cols, size)
    truth = same[rows, cols]
    w = np.where(truth, 1.4 + .85 * (views[rows] != views[cols]), .84)
    scale = FeatureScale().fit(x)
    logistic = LogisticRegression(C=.06, max_iter=175).fit(scale.transform(x), truth, sample_weight=w)
    boost = HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=17, min_samples_leaf=50,
                                            l2_regularization=18., learning_rate=.064, random_state=5839)
    boost.fit(x, truth, sample_weight=w)
    return logistic, scale, boost


def photo_inference(extractor, gallery, query, classes, starts, views, gviews, stats, models):
    counts = np.bincount(classes)
    raw, white = matrices(extractor, query, gallery)
    profiles = [(view_slots(views, names), table) for names, table in stats]
    unusual = .34 * normalize_channel(raw, profiles[0][1][profiles[0][0]]) + .66 * normalize_channel(
        white, profiles[1][1][profiles[1][0]])
    shortlist = np.zeros(raw.shape, dtype=bool)
    for matrix, length in ((raw, 32), (white, 52), (unusual, 65)):
        top = np.argpartition(-matrix, length - 1, axis=1)[:, :length]
        np.put_along_axis(shortlist, top, True, axis=1)
    sift = extractor.evidence_index[query][:, gallery].tocsr()
    shortlist[sift.nonzero()] = True
    row, col = np.where(shortlist)
    logistic, scale, boost = models
    l = np.full(raw.shape, -8., np.float32)
    tree = l.copy()
    for offset in range(0, len(row), 40000):
        a, b = row[offset:offset + 40000], col[offset:offset + 40000]
        x = local_rows(extractor, raw, white, profiles, views, gviews, query, gallery, a, b, counts[classes])
        l[a, b] = logistic.decision_function(scale.transform(x))
        tree[a, b] = logit(np.clip(boost.predict_proba(x)[:, 1], 1e-4, 1 - 1e-4))
    combine = .40 * l + .60 * tree
    highest = reduced(combine, starts)
    good = np.exp(np.clip(combine - highest[:, classes], -15., 0.))
    supported = np.log1p(np.add.reduceat(good, starts, axis=1) - 1)
    same = views[:, None] == gviews[None, :]
    same &= views[:, None] != 'missing'
    s = reduced(np.where(same, combine, -8.), starts)
    d = reduced(np.where(~same, combine, -8.), starts)
    white_rank = reduced(white, starts)
    raw_rank = reduced(raw, starts)
    unusual_rank = reduced(unusual, starts)
    return np.stack([raw_rank, white_rank, unusual_rank, reduced(l, starts), reduced(tree, starts), highest,
                     highest + .18 * supported, s, d], axis=2)


def retrieve(train, frame, species, seed, extractor):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f'{species}_{seed}.npz'
    if seed in EPISODES:
        episode = read(EPISODIC / f'{species}_{seed}.npz')
        gallery, query = episode['gallery'], episode['held_out']
    else:
        gallery, query = catalog_split(train, frame, species, seed)
    if path.exists():
        saved = read(path)
        assert np.array_equal(saved['query'], query)
        return saved
    labels = extractor.labels
    gallery = gallery[np.argsort(labels[gallery], kind='stable')]
    names, starts, classes = np.unique(labels[gallery], return_inverse=True, return_index=True)
    vg, vq = np.split(viewpoint_groups(extractor.views[np.r_[gallery, query]]), [len(gallery)])
    raw, white = matrices(extractor, gallery, gallery)
    raw, white = raw.copy(), white.copy()
    np.fill_diagonal(raw, -2.)
    np.fill_diagonal(white, -2.)
    stats = [profile(values, vg, classes, starts) for values in (raw, white)]
    model = fit_models(extractor, gallery, raw, white, classes, vg, stats)
    del raw, white
    values = []
    for start in range(0, len(query), 180):
        q = slice(start, start + 180)
        values.append(photo_inference(extractor, gallery, query[q], classes, starts, vq[q], vg, stats, model))
    result = {'query': query, 'names': names.astype(str), 'X': np.concatenate(values, axis=0)}
    np.savez_compressed(path, **result)
    print(species, seed, len(query), 'queries and', len(names), 'identity candidates scored', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--species', required=True, choices=SPLITS)
    parser.add_argument('--episodes', action='store_true')
    args = parser.parse_args()
    train, _, frame, _ = load()
    extractor = PairEvidence(frame, args.species)
    seeds = EPISODES if args.episodes else (*SPLITS[args.species], TEST_LIKE_SEED, SECONDARY[args.species], 'test')
    for seed in seeds:
        retrieve(train, frame, args.species, seed, extractor)


if __name__ == '__main__':
    main()
