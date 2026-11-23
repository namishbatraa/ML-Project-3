"""Test robust affine and epipolar verification on independent local matches."""
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from descriptor_search import FOLDER, ranking
from known_identity_head import score
from local_match_audit import points_for
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS, prepare
from run_listwise import CALIBRATION
from sift_inverted import read_descriptors
from sift_vlad import root_sift
from wildlife import ROOT, load


SPECIES = 'leopard'


def support(a, b, source, target):
    if len(a) < 14 or len(b) < 14:
        return np.zeros(2, dtype=np.float32)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(a, b, k=2)
    initial = [match for match, other in forward if match.distance < .87 * other.distance]
    if len(initial) < 14:
        return np.zeros(2, dtype=np.float32)
    backward = {match.queryIdx: match.trainIdx for match in matcher.match(b, a)}
    pairs = [m for m in initial if backward[m.trainIdx] == m.queryIdx]
    if len(pairs) < 14:
        return np.zeros(2, dtype=np.float32)
    p = source[[m.queryIdx for m in pairs]]
    q = target[[m.trainIdx for m in pairs]]

    def evidence(mask, minimum):
        if mask is None:
            return 0.
        active = mask.ravel().astype(bool)
        if active.sum() < minimum:
            return 0.
        p_span = np.ptp(p[active], axis=0) / np.maximum(np.ptp(source, axis=0), 1.)
        q_span = np.ptp(q[active], axis=0) / np.maximum(np.ptp(target, axis=0), 1.)
        area = min(np.prod(p_span), np.prod(q_span))
        return float(active.sum() * np.sqrt(np.clip(area / .18, 0., 1.)))

    _, affine = cv2.estimateAffine2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=4.,
                                    maxIters=480, confidence=.996)
    _, fundamental = cv2.findFundamentalMat(p, q, cv2.USAC_MAGSAC, 2.5, .996, 650)
    return np.array([evidence(affine, 10), evidence(fundamental, 15)], dtype=np.float32)


def verify(train, frame, pack, seed):
    candidate = read(FOLDER / f'{SPECIES}_{seed}_retrieved.npz')
    verified = read(FOLDER / f'{SPECIES}_{seed}_geometry.npz')
    checkpoint = FOLDER / f'{SPECIES}_{seed}_relaxed_geometry.npz'
    query, photos = candidate['query'], candidate['photos'][:, :9]
    assert np.array_equal(query, verified['query'])
    assert np.array_equal(query, pack[1]['query'])
    if checkpoint.exists():
        cached = read(checkpoint)
        assert np.array_equal(query, cached['query'])
        return photos, verified['evidence'], cached['signals']
    cv2.setNumThreads(1)
    weak = (pack[5] < .91) & ((pack[6].max(axis=1) < .93) | (pack[5] > .22))
    active = np.flatnonzero(weak)
    ids = frame.id.to_numpy()
    @lru_cache(maxsize=520)
    def features(i):
        return root_sift(read_descriptors(ids[i], i < len(train))), points_for(ids[i], i < len(train))

    def one(i):
        d, p = features(query[i])
        result = np.zeros((9, 2), dtype=np.float32)
        for j in range(7):
            if verified['evidence'][i, j] >= 16:
                continue
            e, q = features(photos[i, j])
            result[j] = support(d, e, p, q)
        return result
    values = np.zeros((len(query), 9, 2), dtype=np.float32)
    if len(active):
        with ThreadPoolExecutor(max_workers=5) as workers:
            values[active] = list(workers.map(one, active))
    np.savez_compressed(checkpoint, query=query, signals=values)
    print(seed, len(active), 'low-confidence queries rechecked', flush=True)
    return photos, verified['evidence'], values


def main():
    train, test, frame, x = load()
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][SPECIES]
    cfg = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][SPECIES]['setting']
    identity = frame.identity.to_numpy()
    settings = [(a, b, weight) for a, b in ((.75, 0.), (0., .65), (.72, .60)) for weight in (.16, .28)]
    audits = {}
    for seed in SPLITS[SPECIES]:
        pack = prepare(train, frame, x, SPECIES, seed, prior, cfg, None)
        photos, old, new = verify(train, frame, pack, seed)
        def compare(setting):
            a, b, weight = setting
            revised = np.maximum(old, np.maximum(a * new[:, :, 0], b * new[:, :, 1]))
            ranked = ranking(pack, photos, identity, revised, (11., weight))
            return score(pack[0], ranked), revised
        if seed == CALIBRATION:
            chosen = max(settings, key=lambda setting: compare(setting)[0]['all'])
        assessment, strengths = compare(chosen)
        expected = pack[1]['groups']
        correct = identity[photos] == expected[:, None]
        available = (old >= 11.).any(axis=1)
        recovered = ((strengths >= 11.) & correct).any(axis=1) & ~available & ~pack[1]['novel']
        baseline = score(pack[0], pack[2])
        direct = score(pack[0], ranking(pack, photos, identity, old, (11., .18)))
        row = {'baseline': baseline, 'global_geometry': direct, 'expanded_geometry': assessment,
               'new_correct_verified_queries': int(recovered.sum())}
        audits[str(seed)] = row
        print(seed, chosen, row, flush=True)
    result = {'species': SPECIES, 'settings': chosen, 'validation': audits}
    (ROOT / 'relaxed_geometry_results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
