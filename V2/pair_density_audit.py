"""Audit the stronger public submission and test a gallery-trained Gaussian pair matcher."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.linalg import solve

from anchor_portfolio_forecasts import CACHE as CHALLENGER, REFERENCE as CHALLENGER_FILE, prepare as prepare_challenger
from catalog_counterfactual import SECONDARY
from collaborative_ranker import SIGNALS, run
from gallery_match_probability import CACHE as PHOTO
from gallery_metric_modes import TEST_LIKE_SEED, gallery_space
from identity_likelihood import viewpoint_groups
from known_identity_head import UNKNOWN
from latest_portfolio_forecasts import CACHE as BASE, REFERENCE, prepare
from portfolio_ranker import paired_interval
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from sift_query_links import catalog_split
from types import SimpleNamespace
from wildlife import ROOT, load


CACHE = ROOT / 'pair_density_cache'


def pair_examples(g, labels, view):
    """Draw positives across viewpoints and negatives that compete in retrieval."""
    rng = np.random.default_rng(705)
    sim = g @ g.T
    same = labels[:, None] == labels
    options = np.argpartition(-np.where(~same, sim, -2.), 31, axis=1)[:, :32]
    a, b = [], []
    for i in range(len(g)):
        pool = np.flatnonzero(same[i])
        pool = pool[pool != i]
        if not len(pool):
            continue
        near = pool[np.argsort(-sim[i, pool])[:3]]
        cross = pool[view[pool] != view[i]]
        sampled = rng.choice(cross, min(5, len(cross)), replace=False)
        targets = np.unique(np.r_[near, sampled])
        a.extend([i] * len(targets))
        b.extend(targets)
    a, b = np.asarray(a), np.asarray(b)
    negatives = rng.integers(32, size=(len(g), 8))
    return a, b, np.repeat(np.arange(len(g)), 8), np.take_along_axis(options, negatives, axis=1).ravel()


def density(g, a, b, weight, shrink):
    total = weight.sum()
    midpoint = g[a] + g[b]
    delta = g[a] - g[b]
    center = (weight @ midpoint) / total
    terms = []
    for data in (midpoint - center, delta):
        cov = (data.T * weight) @ data / total
        dim = len(cov)
        cov.flat[::dim + 1] += shrink * max(float(np.trace(cov)) / dim, 1e-6)
        terms.append(solve(cov, np.eye(dim), assume_a='pos', check_finite=False).astype(np.float32))
    return terms[0], terms[1], center


def score_pairs(q, g, same, different, midpoint_weight):
    s, td, cm = same
    n, nd, cn = different
    # Expand the quadratic terms to score every query/gallery pair with
    # matrix multiplication. Class-independent intercepts cancel in ranking.
    mid = midpoint_weight * (n - s)
    diff = nd - td
    linear = midpoint_weight * (s @ cm - n @ cn)
    joint = (q @ (mid - diff)) @ g.T
    gallery = .5 * np.einsum('ij,ij->i', g @ (mid + diff), g) + g @ linear
    return joint + gallery[None, :]


def standard(v):
    return (v - v.mean(axis=1, keepdims=True)) / np.maximum(v.std(axis=1, keepdims=True), 1e-6)


def retrieve(train, frame, x, species, seed):
    path = CACHE / f'{species}_{seed}.npz'
    if path.exists():
        return read(path)
    gidx, qidx = catalog_split(train, frame, species, seed)
    names, y = np.unique(frame.iloc[gidx].identity, return_inverse=True)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    gv, qv = views[gidx], views[qidx]
    g, q = gallery_space(x, gidx, qidx, y)
    a, b, c, d = pair_examples(g, y, gv)
    count = np.bincount(y)
    w = 1. / np.sqrt(count[y[a]])
    negative = density(g, c, d, 1. / np.sqrt(count[y[c]]), 1.25)
    positive = density(g, a, b, w, 1.25)
    cross = density(g, a, b, w * np.where(gv[a] == gv[b], .23, 1.), 1.45)
    direct = g @ q.T
    scores = [score_pairs(q, g, positive, negative, k) for k in (.0, .35)]
    scores.append(score_pairs(q, g, cross, negative, .30))
    order = np.argsort(y, kind='stable')
    first = np.r_[0, count.cumsum()[:-1]]
    sharpened = [np.maximum.reduceat(m[:, order], first, axis=1) for m in (*scores, direct.T)]
    base = standard(sharpened[-1])
    photo = read(PHOTO / f'{species}_{seed}.npz')
    assert np.array_equal(qidx, photo['query']) and np.array_equal(names, photo['names'])
    local = standard(photo['X'][:, :, 5])
    robust = .42 * standard(sharpened[1]) + .28 * standard(sharpened[2]) + .18 * base + .12 * local
    values = np.stack([*sharpened, robust, .65 * robust + .35 * local], axis=2)
    seen = np.stack([(qv[:, None] == gv[y == i]).any(axis=1) for i in range(len(names))], axis=1)
    out = {'names': names.astype(str), 'query': qidx, 'X': values.astype(np.float32), 'observed': seen}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def audit(train, test, frame):
    submitted = [pd.read_csv(ROOT / name) for name in (REFERENCE, CHALLENGER_FILE)]
    assert all(f.id.equals(test.id) for f in submitted)
    result = {}
    for sp, dev in SPLITS.items():
        subset = test.species.eq(sp)
        a, b = [f.loc[subset, 'predictions'].str.split().tolist() for f in submitted]
        first_a, first_b = [np.asarray(r)[:, 0] for r in (a, b)]
        item = {'test_changed_lists': sum(x != y for x, y in zip(a, b)),
                'test_changed_first': int(sum(first_a != first_b)),
                'test_novelty_promoted_to_first': int(np.sum((first_a != UNKNOWN) & (first_b == UNKNOWN))),
                'test_novelty_demoted_from_first': int(np.sum((first_a == UNKNOWN) & (first_b != UNKNOWN))),
                'labeled_audit': {}}
        for s in (*dev, TEST_LIKE_SEED, SECONDARY[sp]):
            old, new = [read(folder / f'{sp}_{s}.npz') for folder in (BASE, CHALLENGER)]
            assert np.array_equal(old['query'], new['query'])
            truth, before, after = old['target'], old['before'], new['before']
            credit = 1. / np.arange(1, 6)
            matches = before == truth[:, None]
            delta = ((after == truth[:, None]) - matches.astype(np.int8)) @ credit
            novelty = (before[:, 0] == UNKNOWN) != (after[:, 0] == UNKNOWN)
            item['labeled_audit'][s] = {
                'rows': len(truth), 'baseline': float((matches @ credit).mean()), 'candidate_delta': float(delta.mean()),
                'ci_95': paired_interval(SimpleNamespace(groups=old['groups'], before=before, target=truth), after),
                'correct_below_first': int((matches.any(axis=1) & ~matches[:, 0]).sum()),
                'correct_below_first_with_novelty_duel': int((matches.any(axis=1) & ~matches[:, 0] &
                    ((before[:, 0] == UNKNOWN) | (truth == UNKNOWN))).sum()),
                'absent_from_top5': int((~matches.any(axis=1)).sum()),
                'helped': int(sum(delta > 0)), 'hurt': int(sum(delta < 0)),
                'delta_from_novelty_first_flips': float(delta[novelty].sum() / len(delta)),
            }
            if s == TEST_LIKE_SEED:
                gallery, query = catalog_split(train, frame, sp, s)
                assert np.array_equal(query, old['query'])
                view = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
                coverage = set(zip(frame.iloc[gallery].identity, view[gallery]))
                same_view = np.array([(label, v) in coverage for label, v in zip(truth, view[query])])
                known = truth != UNKNOWN
                strata = {'known_same_view_available': known & same_view,
                          'known_same_view_unavailable': known & ~same_view,
                          'unseen': ~known}
                item['test_like_failure_breakdown'] = {
                    key: {'rows': int(mask.sum()), 'top1': float(matches[mask, 0].mean()),
                          'map5': float((matches[mask] @ credit).mean()),
                          'truth_outside_top5': int(np.sum(~matches[mask].any(axis=1))),
                          'wrongly_ranked_unknown_first': int(np.sum(mask & known & (before[:, 0] == UNKNOWN)))}
                    for key, mask in strata.items() if mask.any()}
        result[sp] = item
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    train, test, frame, features = load()
    prepare(train, frame, features)
    prepare_challenger(train, frame, features)
    report = {'public_scores_reported': {REFERENCE: .85819, CHALLENGER_FILE: .85712},
              'species': audit(train, test, frame)}
    (ROOT / 'public_regression_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    if not args.audit_only:
        SIGNALS['pair_density'] = (retrieve, (0, 1, 2, 4, 5))
        for species, dev in SPLITS.items():
            seeds = (*dev, TEST_LIKE_SEED, SECONDARY[species])
            run(train, test, frame, features, species, seeds, 'pair_density', archive=BASE, reference=REFERENCE)
