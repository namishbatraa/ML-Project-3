"""Reproduce submission_joint_specialists_leopard.csv from saved portfolio forecasts.

The upstream input is portfolio_forecast_cache/{species}_{split}.npz,
written by the previously fitted listwise portfolio. This file retrains the
same Ridge and histogram gradient boosting models on the four specialist
signals and assembles both species' predictions. It never reads an existing
submission CSV to generate predictions.

The specialist caches are optional. If missing, their original feature
extractors below rebuild them in memory from the competition descriptors.
The frozen validation galleries use the original feature-only splits.

Example:
    python best.py --validate --verify
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '2')

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, eigh, solve_triangular
from scipy.special import ndtri, softmax
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.kernel_approximation import PolynomialCountSketch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.utils.extmath import randomized_svd


ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('WILDLIFE_DATA_DIR', str(Path.home() / 'Downloads' / 'projectwild3')))
DEVELOPMENT = (6300, 51901, 44291)
CHECKS = (73991, 8881)
THRESHOLD = .016
UNKNOWN = 'new_individual'
OTHER = '__outside_retrieved_identities__'
REFERENCE_DIGEST = 'fcba7ced5e2a4a10bd5c9b4d41b72c28f19a2d27ce2e5e0d9d9d5859b36e4c52'
REBUILD_SPECIALISTS = False


def read(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def forecasts(species, split):
    path = ROOT / 'portfolio_forecast_cache' / f'{species}_{split}.npz'
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing upstream portfolio forecast {path}. Point --cache-dir at the original project caches.'
        )
    return read(path)


def tables_dir():
    nested = DATA / 'reid_student_data_main'
    return nested if nested.is_dir() else DATA


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def viewpoint_groups(values):
    return np.asarray(['left' if 'left' in view else 'right' if 'right' in view else view
                       for view in values])


class FeatureScale:
    def fit(self, x):
        self.keep = ~np.isnan(x).all(axis=0)
        values = x[:, self.keep]
        self.mean = np.nanmean(values, axis=0)
        self.std = np.maximum(np.nanstd(values, axis=0), 1e-4)
        self.missing_indicators = np.isnan(values).mean(axis=0) > .015
        return self

    def transform(self, x):
        x = x[:, self.keep]
        missing = np.isnan(x[:, self.missing_indicators])
        scaled = (x - self.mean) / self.std
        return np.column_stack([np.clip(np.nan_to_num(scaled), -6., 6.), missing]).astype(np.float32)


def anchor(mass, names, before):
    mass = mass.copy()
    available = np.ones(mass.shape, dtype=bool)
    rows = np.arange(len(before))
    for rank in range(5):
        proposal = before[:, rank]
        keep = proposal != UNKNOWN
        col = np.searchsorted(names, proposal[keep])
        assert np.array_equal(names[col], proposal[keep])
        chosen = rows[keep]
        leader = np.where(available[keep], mass[keep], -1.).argmax(axis=1)
        memory = mass[chosen, col].copy()
        mass[chosen, col] = mass[chosen, leader]
        mass[chosen, leader] = memory
        available[chosen, col] = False
    return mass


def specialists(train, frame, features, split):
    loaders = (
        (retrieve_activation, (1, 3)),
        (retrieve_collaborative, (2, 3)),
        (retrieve_scene, (1, 4)),
        (retrieve_transport, (0, 3, 4)),
    )
    signals, reference = [], None
    for load, channels in loaders:
        result = load(train, frame, features, 'leopard', split)
        if reference is None:
            reference = result
        else:
            assert np.array_equal(reference['query'], result['query'])
            assert np.array_equal(reference['names'], result['names'])
        signals.append(result['X'][:, :, channels])
    return {**reference, 'X': np.concatenate(signals, axis=2)}


def evidence(previous, gallery):
    cols, queries = gallery['names'], gallery['query']
    assert np.array_equal(previous['query'], queries), 'Portfolio and specialist query orders differ'
    row = np.repeat(np.arange(len(queries)), np.diff(previous['span']))
    names = previous['names']
    keep = (names != UNKNOWN) & (names != OTHER)
    columns = np.searchsorted(cols, names[keep])
    assert np.array_equal(cols[columns], names[keep])
    probability = np.zeros((len(queries), len(cols)), dtype=np.float32)
    probability[row[keep], columns] = previous['posterior'][keep]
    absent = probability == 0
    outside = previous['posterior'][names == OTHER]
    probability += absent * (outside / np.maximum(absent.sum(axis=1), 1))[:, None]
    probability /= probability.sum(axis=1, keepdims=True)
    prior = anchor(probability, cols, previous['before'])
    x = gallery['X']
    scaled = (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-7)
    case = SimpleNamespace(**{k: previous[k] for k in ('before', 'target', 'known', 'weights', 'groups')})
    return case, prior, previous['posterior'][names == UNKNOWN], scaled, gallery['observed'], cols


@dataclass
class Case:
    fold_data: dict
    before: np.ndarray
    target: np.ndarray
    actions: np.ndarray
    info: np.ndarray
    receiver: np.ndarray
    gain: np.ndarray
    weights: np.ndarray


def move(before, label, rank):
    known = before != UNKNOWN
    ordinary = before[known]
    rest = ordinary[ordinary != label]
    updated = np.concatenate([rest[:rank], [label], rest[rank:]])[:len(ordinary)]
    output = before.copy()
    output[known] = updated
    return output


def actions(inputs):
    case, prior, novelty, profiles, seen, names = inputs
    score_order = np.argsort(-profiles, axis=1, kind='stable')
    score_ranks = np.argsort(score_order, axis=1, kind='stable')
    credit = 1. / np.arange(1, 6)
    base = (case.before == case.target[:, None]) @ credit
    choices, features, receiver, gain = [], [], [], []
    for i, columns in enumerate(score_order):
        if prior[i].max() > .94 or novelty[i] > .94 or not np.any(profiles[i]):
            continue
        current = case.before[i]
        known = current[current != UNKNOWN]
        baseline = np.searchsorted(names, known)
        leader = baseline[0]
        nominees = np.unique(columns[:3])
        for col in nominees:
            if col == leader:
                continue
            existing = np.flatnonzero(baseline == col)
            original = int(existing[0]) if len(existing) else 5
            row = np.r_[profiles[i, col], profiles[i, col] - profiles[i, leader],
                        np.log1p(score_ranks[i, col]), np.log1p(score_ranks[i, leader]),
                        prior[i, col], prior[i, leader], novelty[i],
                        np.log(max(prior[i, col], 1e-8) / max(prior[i, leader], 1e-8)),
                        seen[i, col], seen[i, leader], original, (score_ranks[i, col] < 3).sum()]
            for slot in range(min(original, len(known))):
                changed = move(current, names[col], slot)
                choices.append(changed)
                features.append(np.r_[row, slot, prior[i, baseline[slot]], 0.])
                receiver.append(i)
                gain.append(float((changed == case.target[i]) @ credit - base[i]))
    owner = np.array(receiver, dtype=np.int32)
    fold_data = {'X': prior[:, :1], 'groups': case.groups, 'y': case.known}
    return Case(fold_data, case.before, case.target, np.array(choices),
                np.array(features, dtype=np.float32), owner, np.array(gain), case.weights)


def matched_folds(seed, case):
    if seed == 'test':
        yield None
        return
    data = read(ROOT / 'query_rank_cache' / 'leopard_6300.npz') if seed == 6300 else case.fold_data
    for _, rows in GroupKFold(4).split(data['X'], data['y'], data['groups']):
        yield np.unique(data['groups'][rows])


def predict_action_gain(source, target, seed):
    if not len(target.gain):
        return np.empty(0)
    x = np.concatenate([case.info for case in source])
    y = np.concatenate([case.gain for case in source])
    groups = np.concatenate([case.fold_data['groups'][case.receiver] for case in source])
    weights = np.concatenate([case.weights[case.receiver] / np.sqrt(
        np.bincount(case.receiver, minlength=len(case.before))[case.receiver]) for case in source])
    labels = target.fold_data['groups'][target.receiver]
    ridge = np.full(len(labels), -np.inf)
    trees = ridge.copy()
    for omitted in matched_folds(seed, target):
        fitting = np.ones(len(x), dtype=bool) if omitted is None else ~np.isin(groups, omitted)
        query = np.ones(len(labels), dtype=bool) if omitted is None else np.isin(labels, omitted)
        if not query.any():
            continue
        scale = FeatureScale().fit(x[fitting])
        model = Ridge(alpha=52.).fit(scale.transform(x[fitting]), y[fitting], sample_weight=weights[fitting])
        ridge[query] = model.predict(scale.transform(target.info[query]))
        tree = HistGradientBoostingRegressor(max_iter=85, max_leaf_nodes=9, l2_regularization=24.,
                                             min_samples_leaf=28, learning_rate=.062, random_state=3242)
        tree.fit(x[fitting], y[fitting], sample_weight=weights[fitting])
        trees[query] = tree.predict(target.info[query])
    assert np.isfinite(ridge).all() and np.isfinite(trees).all()
    return .45 * ridge + .55 * trees


def revise(case, prediction):
    output = case.before.copy()
    if not len(case.gain):
        return output
    values = prediction.copy()
    values[case.info[:, -1] != 0] = -np.inf
    winner = np.full(len(output), THRESHOLD)
    np.maximum.at(winner, case.receiver, values)
    use = (values > THRESHOLD) & (values == winner[case.receiver])
    selected = np.full(len(output), -1, dtype=int)
    np.maximum.at(selected, case.receiver[use], np.flatnonzero(use))
    active = selected >= 0
    output[active] = case.actions[selected[active]]
    return output


def check_submission(output, test, train):
    sample = pd.read_csv(tables_dir() / 'sample_submission.csv')
    if not output.id.equals(test.id) or not output.id.is_unique or not output.columns.equals(sample.columns):
        raise ValueError('Submission columns or test IDs differ from the competition files')
    known = train.set_index('identity').species.to_dict()
    for tokens, species in zip(output.predictions.str.split(), test.species):
        if len(tokens) != 5 or len(set(tokens)) != 5:
            raise ValueError('Each sighting must have five distinct predictions')
        if any(name != UNKNOWN and known.get(name) != species for name in tokens):
            raise ValueError(f'Prediction outside the {species} catalog')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--cache-dir', type=Path, default=ROOT,
                        help='original workspace containing portfolio forecasts and feature caches')
    parser.add_argument('--data-dir', type=Path, default=DATA, help='competition dataset directory')
    parser.add_argument('--output', type=Path, default=Path('submission_joint_specialists_reproduced.csv'))
    parser.add_argument('--validate', action='store_true', help='also replay the frozen labeled split evaluations')
    parser.add_argument('--verify', action='store_true', help='require the original CSV SHA-256 checksum')
    parser.add_argument('--rebuild-specialists', action='store_true', help='recompute specialist features in memory')
    args = parser.parse_args()
    configure(args.cache_dir, args.data_dir, args.rebuild_specialists)
    train, test = [pd.read_csv(tables_dir() / f'{part}.csv') for part in ('train', 'test')]
    frame = pd.concat([train, test], ignore_index=True)
    splits = (*DEVELOPMENT, *CHECKS, 'test') if args.validate else (*DEVELOPMENT, 'test')
    old = {s: forecasts('leopard', s) for s in splits}
    hyena = forecasts('hyena', 'test')
    raw = load_global_features(frame) if needs_global_features(splits) else None
    cases = {s: actions(evidence(old[s], specialists(train, frame, raw, s))) for s in splits}
    if args.validate:
        for seed in (*DEVELOPMENT, *CHECKS):
            case = cases[seed]
            prediction = predict_action_gain([cases[s] for s in DEVELOPMENT if s != seed], case, seed)
            output = revise(case, prediction)
            credit = 1. / np.arange(1, 6)
            baseline = ((case.before == case.target[:, None]) @ credit).mean()
            result = ((output == case.target[:, None]) @ credit).mean()
            print(f'Leopard split {seed} MAP@5 {baseline:.8f} → {result:.8f}')
    test_case = cases['test']
    predicted = revise(test_case, predict_action_gain([cases[s] for s in DEVELOPMENT], test_case, 'test'))
    result = test[['id']].copy()
    for species, rows, ranks in [
        ('hyena', hyena['query'], hyena['before']),
        ('leopard', old['test']['query'], predicted),
    ]:
        ids = frame.iloc[rows].id
        if not set(ids) == set(test.loc[test.species.eq(species), 'id']) or len(ids) != ids.nunique():
            raise ValueError(f'Forecast rows do not match the official {species} test IDs')
        result.loc[test.species.eq(species), 'predictions'] = test.id.map(
            pd.Series([' '.join(row) for row in ranks], index=ids))
    check_submission(result, test, train)
    csv = result.to_csv(index=False, lineterminator='\n').encode('utf-8')
    checksum = sha256(csv).hexdigest()
    if args.verify and checksum != REFERENCE_DIGEST:
        raise ValueError(f'Reference checksum mismatch. Produced {checksum}, expected {REFERENCE_DIGEST}')
    output = args.output.resolve()
    if output == ROOT / 'submission_joint_specialists_leopard.csv' and checksum != REFERENCE_DIGEST:
        raise ValueError('The generated output differs from the original submission')
    output.write_bytes(csv)
    print(f'Saved {len(result)} predictions to {output}')
    print(f'SHA-256 {checksum}')


def configure(root, data, rebuild):
    global ROOT, DATA, REBUILD_SPECIALISTS
    ROOT, DATA = root.expanduser().resolve(), data.expanduser().resolve()
    REBUILD_SPECIALISTS = rebuild


def needs_global_features(splits):
    directories = ('activation_copula_cache', 'collaborative_gallery_cache',
                   'scene_context_cache', 'partial_sift_transport_cache')
    return REBUILD_SPECIALISTS or any(
        not (ROOT / directory / f'leopard_{split}.npz').is_file()
        for directory in directories for split in splits
    )


def load_global_features(frame):
    data = tables_dir()
    ids = pd.read_csv(data / 'miewid_ids.csv').id
    position = pd.Index(ids).get_indexer(frame.id)
    if np.any(position < 0):
        raise ValueError('Global features are missing one or more official image IDs')
    return np.load(data / 'miewid_features.npy')[position].astype(np.float32)


# The four specialist extractors use the original gallery/test splits.
def catalog_split(train, frame, features, species, seed):
    mask = frame.species.to_numpy() == species
    if seed == 'test':
        return np.flatnonzero(mask[:len(train)]), len(train) + np.flatnonzero(mask[len(train):])
    if seed == 73991:
        saved = read(ROOT / f'test_like_{species}_{seed}.npz')
        return saved['gallery'], saved['query']
    if seed in (51901, 44291):
        return stress_split(train, species, cosine(features), seed)
    gallery, queries = simulated_split(train, seed)
    return gallery[mask[gallery]], queries[mask[queries]]


def cosine(features):
    path = ROOT / 'cosine.npy'
    if path.exists():
        return np.load(path, mmap_mode='r')
    x = normalize(features)
    raw = x @ x.T
    return raw


class PairEvidence:
    """The raw and whitened cosine matrices used by partial SIFT transport."""

    def __init__(self, frame, species, features):
        indices = np.flatnonzero(frame.species.to_numpy() == species)
        self.local = np.full(len(frame), -1)
        self.local[indices] = np.arange(len(indices))
        self.raw = cosine(features)
        path = ROOT / f'sim_{species}_0.5.npy'
        if path.exists():
            self.white = np.load(path, mmap_mode='r')
        else:
            g = normalize(features[indices])
            g = g - g.mean(axis=0)
            eig, axes = eigh(g.T @ g / len(g))
            projected = normalize((g @ axes) * np.maximum(eig, 1e-7)[None, :]**-.25)
            self.white = projected @ projected.T


def simulated_split(train, seed, unseen=.15):
    rng = np.random.default_rng(seed)
    gallery, queries = [], []
    for _, part in train.groupby('species'):
        ids = part.identity.unique().copy()
        rng.shuffle(ids)
        unknown = set(ids[:round(unseen * len(ids))])
        for identity, group in part.groupby('identity'):
            ix = group.index.to_numpy().copy()
            rng.shuffle(ix)
            if identity in unknown:
                # Evaluate a subsample of each withheld identity so prolific
                # unknown identities do not dominate the query metric.
                queries.extend(ix[:max(1, round(.35 * len(ix)))])
            else:
                n = max(1, round(.25 * len(ix))) if len(ix) > 1 else 0
                queries.extend(ix[:n])
                gallery.extend(ix[n:])
    return np.array(gallery), np.array(queries)


def stress_split(train, species, raw, seed=44291):
    """Hide visual bursts of known individuals plus entirely unseen identities."""
    rng = np.random.default_rng(seed)
    part = train[train.species == species]
    identities = part.identity.unique()
    unknown = set(rng.choice(identities, size=round(.23 * len(identities)), replace=False))
    gallery, queries = [], []
    for label, group in part.groupby('identity'):
        ix = group.index.to_numpy()
        seed = rng.choice(ix)
        local = np.argsort(-raw[seed, ix])
        if label in unknown:
            queries.extend(ix[local[:max(1, round(.45 * len(ix)))]])
        elif len(ix) > 1:
            # Hold out a cohesive cluster, keeping at least one gallery photo.
            n = min(len(ix) - 1, max(1, round(.30 * len(ix))))
            queries.extend(ix[local[:n]])
            gallery.extend(ix[local[n:]])
        else:
            gallery.extend(ix)
    return np.array(gallery), np.array(queries)


def read_descriptors(image, is_train):
    partition = 'train' if is_train else 'test'
    return np.load(DATA / f'sift_features_{partition}.npz' / f'{image}_desc.npy')


def points_for(image, is_train):
    partition = 'train' if is_train else 'test'
    path = DATA / f'sift_features_{partition}.npz' / f'{image}_xy.npy'
    return np.load(path).astype(np.float32)


def root_sift(desc):
    desc = desc.astype(np.float32)
    return np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1))


def gallery_space(features, gallery, queries, classes):
    a, b = normalize(features[gallery]), normalize(features[queries])
    center = a.mean(axis=0)
    a, b = a - center, b - center
    _, singular, axes = randomized_svd(a, n_components=448, n_iter=4, random_state=9564)
    projection = axes.T / np.maximum(singular, np.median(singular) * .5)**.17
    a, b = a @ projection, b @ projection
    residual = a.copy()
    for label in np.unique(classes):
        mask = classes == label
        residual[mask] -= residual[mask].mean(axis=0)
    eigenvalues, rotation = eigh(residual.T @ residual / len(a), check_finite=False)
    within = rotation / np.sqrt(np.maximum(eigenvalues, 0) + .9 * eigenvalues.mean())
    return normalize(a @ within), normalize(b @ within)


# Specialist 1. Gallery-calibrated descriptor activation ranks.


def empirical_ranks(gallery, query):
    reference = np.sort(gallery, axis=0)
    train = np.empty_like(gallery)
    test = np.empty_like(query)
    for j in range(reference.shape[1]):
        ranked = reference[:, j]
        for vector, result in ((gallery, train), (query, test)):
            low = np.searchsorted(ranked, vector[:, j], side='left')
            high = np.searchsorted(ranked, vector[:, j], side='right')
            result[:, j] = (.5 + (low + high) / 2) / (len(gallery) + 1)
    return train, test


def residual_metric(gallery, query, labels, gv, qv):
    count = np.bincount(labels)
    total = np.zeros((len(count), gallery.shape[1]), dtype=np.float32)
    np.add.at(total, labels, gallery)
    center = (total / count[:, None]).astype(np.float32)
    residual = gallery - center[labels]
    for pose in ('left', 'right', 'front', 'back'):
        take = gv == pose
        if take.sum() < 20:
            continue
        offset = residual[take].sum(axis=0) / (take.sum() + 35.)
        gallery[take] -= offset
        query[qv == pose] -= offset
    _, s, basis = randomized_svd(residual, n_components=288, n_iter=4, random_state=7409)
    attenuation = 1. - (s / np.maximum(s + np.median(s) * 1.4, 1e-6))**.8
    axes = basis.T * (1. - attenuation)
    gallery -= (gallery @ axes) @ basis
    query -= (query @ axes) @ basis
    return normalize(gallery), normalize(query)


def retrieve_activation(train, frame, features, species, seed):
    path = ROOT / 'activation_copula_cache' / f'{species}_{seed}.npz'
    if path.exists() and not REBUILD_SPECIALISTS:
        return read(path)
    gallery, query = catalog_split(train, frame, features, species, seed)
    names, labels = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    g, q = empirical_ranks(features[gallery], features[query])
    u, v = [ndtri(p).astype(np.float32) for p in (g, q)]
    vg = viewpoint_groups(frame.iloc[gallery].viewpoint.fillna('missing').to_numpy())
    vq = viewpoint_groups(frame.iloc[query].viewpoint.fillna('missing').to_numpy())

    def energy(g, q):
        return normalize(q) @ normalize(g).T

    full = energy(u, v)
    a, b = residual_metric(u.copy(), v.copy(), labels, vg, vq)
    filtered = b @ a.T
    rare_high = energy(np.maximum(u - 1.06, 0), np.maximum(v - 1.06, 0))
    rare_low = energy(np.maximum(-u - 1.06, 0), np.maximum(-v - 1.06, 0))
    robust = energy(np.tanh(u), np.tanh(v))
    combined = .33 * full + .39 * filtered + .13 * rare_high + .07 * rare_low + .08 * robust
    values = (full, filtered, rare_high, rare_low, robust, combined)
    ranks = np.argsort(labels, kind='stable')
    starts = np.r_[0, np.cumsum(np.bincount(labels))[:-1]]
    features = np.stack([np.maximum.reduceat(s[:, ranks], starts, axis=1) for s in values], axis=2)
    same = np.stack([(vq[:, None] == vg[labels == j]).any(axis=1) for j in range(len(names))], axis=1)
    out = {'names': names.astype(str), 'query': query, 'X': features, 'observed': same}
    return out


# Specialist 2. Collaborative reconstruction in linear and polynomial spaces.


def removal_scores(g, q, classes, gv, qv, ridge, by_pose=False):
    """Compare ridge reconstruction with and without each candidate identity."""
    count = np.bincount(classes)
    result = np.empty((len(q), len(count), 3), dtype=np.float32)
    orientation = qv if by_pose else np.full(len(q), 'all')
    by_identity = [np.flatnonzero(classes == col) for col in range(len(count))]
    for side in np.unique(orientation):
        use = orientation == side
        same_side = (gv == side) & (side != 'missing')
        scale = count[classes] ** -.28
        if by_pose:
            # Fit the nuisance covariance for this pose while pooling other
            # viewpoints so candidates with no matching view still contribute.
            scale *= np.where(same_side, 1.4, .74)
        weighted = (g * scale[:, None]).astype(np.float32)
        cov = weighted.T @ weighted
        cov.flat[::len(cov) + 1] += ridge * np.trace(cov) / len(cov)
        triangle = cholesky(cov, lower=True, check_finite=False)
        gal = solve_triangular(triangle, weighted.T, lower=True, check_finite=False).T
        qry = solve_triangular(triangle, q[use].T, lower=True, check_finite=False).T
        score = qry @ gal.T
        for col, images in enumerate(by_identity):
            a = gal[images]
            influence = np.eye(len(images), dtype=a.dtype) - a @ a.T
            block = cholesky(influence, lower=True, check_finite=False)
            # The Woodbury identity computes every leave-class-out comparison
            # from one covariance fit. The corrected residual is squared, so
            # retain a signed channel to distinguish alignment from opposition.
            response = score[:, images].T
            adjusted = solve_triangular(block, response, lower=True, check_finite=False)
            norm = (a * a).sum(axis=1)
            strongest = np.max(response / np.sqrt(np.maximum(norm[:, None], 1e-8)), axis=0)
            energy = np.square(adjusted).sum(axis=0)
            expected = max(float(norm.sum()), 1e-8)
            result[use, col, :] = np.column_stack([
                strongest, energy / expected**.55, np.maximum(strongest, 0) * np.sqrt(energy / expected**.45),
            ])
    return result


def retrieve_collaborative(train, frame, features, species, seed):
    path = ROOT / 'collaborative_gallery_cache' / f'{species}_{seed}.npz'
    if path.exists() and not REBUILD_SPECIALISTS:
        return read(path)
    gallery, query = catalog_split(train, frame, features, species, seed)
    truth = frame.identity.to_numpy()
    names, labels = np.unique(truth[gallery], return_inverse=True)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    g, q = gallery_space(features, gallery, query, labels)
    gv, qv = views[gallery], views[query]
    polynomial = PolynomialCountSketch(degree=2, gamma=.70, coef0=.30, n_components=576, random_state=20891)
    kg, kq = polynomial.fit_transform(g), polynomial.transform(q)
    center = kg.mean(axis=0)
    kg, kq = normalize(kg - center).astype(np.float32), normalize(kq - center).astype(np.float32)
    scores = [removal_scores(g, q, labels, gv, qv, ridge=.72),
              removal_scores(g, q, labels, gv, qv, ridge=.36, by_pose=True),
              removal_scores(kg, kq, labels, gv, qv, ridge=.78)]
    observed = np.stack([(qv[:, None] == gv[labels == i]).any(axis=1) for i in range(len(names))], axis=1)
    result = {'names': names.astype(str), 'query': query, 'X': np.concatenate(scores, axis=2), 'observed': observed}
    return result


# Specialist 3. Texture and context near the edge of the SIFT keypoint cloud.


def peripheral(points):
    if not len(points):
        return np.empty(0, dtype=np.float32)
    lo, hi = np.quantile(points, [.05, .95], axis=0)
    position = (points - lo) / np.maximum(hi - lo, 1.)
    distance = np.max(np.abs(position - .5), axis=1)
    # Edge texture is a weak context cue, so pool it without pretending that
    # a specific point is in the background.
    return (.10 + .90 * np.clip((distance - .17) / .37, 0., 1.)**2).astype(np.float32)


def fit_dictionary(photos, count):
    rng = np.random.default_rng(966153)
    take = []
    for x, weight in photos[:count]:
        if len(x):
            j = rng.choice(len(x), min(15, len(x)), replace=False, p=weight / weight.sum())
            take.append(x[j])
    samples = np.concatenate(take)
    if len(samples) > 44000:
        samples = samples[rng.choice(len(samples), 44000, replace=False)]
    pca = PCA(n_components=25, random_state=8917, whiten=True).fit(samples)
    vectors = pca.transform(samples)
    dictionary = MiniBatchKMeans(n_clusters=72, n_init=2, batch_size=2048, random_state=95111)
    dictionary.fit(vectors)
    return pca, dictionary


def describe(photo, dictionary):
    x, weight = photo
    pca, words = dictionary
    k = words.n_clusters
    if not len(x):
        return np.zeros(k, dtype=np.float32), np.zeros(k * (1 + pca.n_components_), dtype=np.float32)
    values = pca.transform(x)
    assignment = words.predict(values)
    histogram = np.bincount(assignment, weights=weight, minlength=k)
    histogram /= np.maximum(histogram.sum(), 1e-7)
    residual = np.zeros(words.cluster_centers_.shape, dtype=np.float32)
    np.add.at(residual, assignment, (values - words.cluster_centers_[assignment]) * weight[:, None])
    pooled = normalize(residual).ravel()
    return np.sqrt(histogram).astype(np.float32), np.r_[np.sqrt(histogram), .20 * pooled].astype(np.float32)


def prevalence(g, q, labels, size, n_classes):
    model = MiniBatchKMeans(n_clusters=size, n_init=3, batch_size=768, random_state=88677).fit(g)
    gd = model.transform(g)**2
    qd = model.transform(q)**2
    scale = np.maximum(np.median(np.min(gd, axis=1)) * .42, 1e-5)
    group_g, group_q = softmax(-gd / scale, axis=1), softmax(-qd / scale, axis=1)
    count = np.bincount(labels, minlength=n_classes)
    summed = np.zeros((len(count), size), dtype=np.float32)
    np.add.at(summed, labels, group_g)
    population = group_g.mean(axis=0)
    density = (summed + 2.2 * population) / (count[:, None] + 2.2)
    return np.log(np.maximum(group_q @ (density / np.maximum(population, 1e-7)).T, 1e-5))


def retrieve_scene(train, frame, features, species, seed):
    path = ROOT / 'scene_context_cache' / f'{species}_{seed}.npz'
    if path.exists() and not REBUILD_SPECIALISTS:
        return read(path)
    gallery, query = catalog_split(train, frame, features, species, seed)
    names, y = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    chosen = np.r_[gallery, query]
    photos = []
    for row, identifier in zip(chosen, frame.iloc[chosen].id):
        is_train = row < len(train)
        raw = root_sift(read_descriptors(identifier, is_train))
        xy = points_for(identifier, is_train)
        assert len(raw) == len(xy)
        photos.append((raw, peripheral(xy)))
    fit = fit_dictionary(photos, len(gallery))
    histogram, residual = (np.stack(x) for x in zip(*(describe(p, fit) for p in photos)))
    del photos
    residual = normalize(residual)
    g, q = len(gallery), len(query)
    has_sift = (histogram**2).sum(axis=1) > 0
    keep = has_sift[:g]
    # Some photos have no keypoints. Their context has no evidentiary value.
    order = np.argsort(y, kind='stable')
    splits = np.r_[0, np.cumsum(np.bincount(y))[:-1]]
    h = histogram[g:] @ histogram[:g][order].T
    v = residual[g:] @ residual[:g][order].T
    best_h = np.maximum.reduceat(h, splits, axis=1)
    best_v = np.maximum.reduceat(v, splits, axis=1)
    # An identity without SIFT observations falls back to the population
    # context distribution rather than learning from all-zero descriptors.
    coarse = prevalence(histogram[:g][keep], histogram[g:], y[keep], 28, len(names))
    fine = prevalence(histogram[:g][keep], histogram[g:], y[keep], 77, len(names))
    joint = .57 * best_h + .43 * best_v + .063 * (.45 * coarse + .55 * fine)
    x = np.stack([best_h, best_v, coarse, fine, joint], axis=2)
    x[~has_sift[g:]] = 0.
    observed = np.stack([(views[query, None] == views[gallery][y == i]).any(axis=1)
                         for i in range(len(names))], axis=1)
    assert len(query) == q and x.shape[:2] == observed.shape
    result = {'names': names.astype(str), 'query': query, 'X': x, 'observed': observed}
    return result


# Specialist 4. Partial transport between SIFT descriptor distributions.


def transport_dictionary(items, gallery_size):
    rng = np.random.default_rng(48501)
    samples = [x[rng.choice(len(x), min(16, len(x)), replace=False)]
               for x, _ in items[:gallery_size] if len(x)]
    samples = np.concatenate(samples)
    if len(samples) > 48000:
        samples = samples[rng.choice(len(samples), 48000, replace=False)]
    pca = PCA(n_components=24, random_state=80116).fit(samples)
    scale = (pca.explained_variance_ / np.median(pca.explained_variance_))**.27
    centers = MiniBatchKMeans(n_clusters=36, n_init=2, batch_size=2048, random_state=9751)
    centers.fit(pca.transform(samples) / scale)
    return pca, scale, centers


def summarize(descriptors, xy, model):
    pca, scale, codebook = model
    shape = codebook.cluster_centers_.shape
    weight = np.zeros(shape[0], dtype=np.float32)
    centers = np.zeros(shape, dtype=np.float32)
    position = weight.copy()
    if not len(descriptors):
        return centers, weight, position
    projected = pca.transform(descriptors) / scale
    component = codebook.predict(projected)
    lo, hi = np.quantile(xy, (.05, .95), axis=0)
    point = (xy - lo) / np.maximum(hi - lo, 1.)
    radius = np.minimum(np.linalg.norm(point - .5, axis=1), .85)
    np.add.at(weight, component, 1)
    np.add.at(centers, component, projected)
    np.add.at(position, component, radius)
    count = np.maximum(weight, 1.)
    return (centers / count[:, None], weight, position / count)


def transport(x, y, a, b, left, right):
    valid = (a[:, :, None] > 0.) & (b[:, None, :] > 0.)
    # Descriptor means represent the patches that actually occur in a
    # sighting. A weak radial constraint discourages moving all mass from
    # the center of one keypoint cloud to the edge of another.
    xx = np.einsum('bid,bid->bi', x, x)[:, :, None]
    yy = np.einsum('bid,bid->bi', y, y)[:, None, :]
    cost = (xx + yy - 2 * (x @ y.transpose(0, 2, 1))) / x.shape[2]
    cost = np.maximum(cost, 0.) + .075 * np.abs(left[:, :, None] - right[:, None, :])
    k = np.where(valid, np.exp(-np.minimum(cost / .083, 60.)), 0.)
    u, v = a.copy(), b.copy()
    # Unbalanced entropic transport can leave unmatched keypoints behind.
    for _ in range(8):
        u = (a / np.maximum((k @ v[:, :, None])[:, :, 0], 1e-14))**.69
        v = (b / np.maximum((k.transpose(0, 2, 1) @ u[:, :, None])[:, :, 0], 1e-14))**.69
    coupling = k * u[:, :, None] * v[:, None, :]
    agreement = (coupling * np.exp(-cost / .23)).sum(axis=(1, 2))
    minimum_a = np.max(np.where(valid, np.exp(-cost / .15), 0.), axis=2)
    minimum_b = np.max(np.where(valid, np.exp(-cost / .15), 0.), axis=1)
    nearest = np.sqrt((minimum_a * a).sum(axis=1) * (minimum_b * b).sum(axis=1))
    return agreement, nearest


def retrieve_transport(train, frame, features, species, seed):
    file = ROOT / 'partial_sift_transport_cache' / f'{species}_{seed}.npz'
    if file.exists() and not REBUILD_SPECIALISTS:
        return read(file)
    gallery, query = catalog_split(train, frame, features, species, seed)
    names, labels = np.unique(frame.iloc[gallery].identity.to_numpy(), return_inverse=True)
    ids = np.r_[gallery, query]
    items = []
    for i, identifier in zip(ids, frame.iloc[ids].id):
        known = i < len(train)
        items.append((root_sift(read_descriptors(identifier, known)), points_for(identifier, known)))
    model = transport_dictionary(items, len(gallery))
    desc, hist, radius = (np.stack(values).astype(np.float32)
                          for values in zip(*(summarize(x, p, model) for x, p in items)))
    del items

    # Different texture channels propose pairs before the more expensive
    # distribution comparison. Include global nearest neighbors as well.
    split = len(gallery)
    weights = hist**.62
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-7)
    normalized = normalize(np.sqrt(weights))
    texture = normalized[split:] @ normalized[:split].T
    residual = (desc - model[2].cluster_centers_[None, :, :]) * weights[:, :, None]**.42
    pooled = normalize(residual.reshape(len(ids), -1))
    patches = pooled[split:] @ pooled[:split].T
    extractor = PairEvidence(frame, species, features)
    raw = np.asarray(extractor.raw[np.ix_(query, gallery)])
    white = np.asarray(extractor.white[np.ix_(extractor.local[query], extractor.local[gallery])])
    support = np.zeros(raw.shape, dtype=bool)
    for values, width in ((texture, 30), (patches, 42), (raw, 16), (white, 22)):
        indices = np.argpartition(-values, width - 1, axis=1)[:, :width]
        np.put_along_axis(support, indices, True, axis=1)
    support &= (hist[split:].sum(axis=1) > 0.)[:, None] & (hist[:split].sum(axis=1) > 0.)[None, :]
    rows, columns = np.where(support)
    scores = np.full((len(query), len(names), 5), -.50, dtype=np.float32)
    for start in range(0, len(rows), 2048):
        r, c = rows[start:start+2048], columns[start:start+2048]
        j = r + split
        a, b = transport(desc[j], desc[c], weights[j], weights[c], radius[j], radius[c])
        coarse = .73 * patches[r, c] + .27 * texture[r, c]
        global_ = .65 * white[r, c] + .35 * raw[r, c]
        blend = .34 * a + .24 * b + .42 * coarse
        channels = (a, b, coarse, blend, .61 * global_ + .39 * blend)
        for k, values in enumerate(channels):
            np.maximum.at(scores[:, :, k], (r, labels[c]), values)
    views = viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
    observed = np.stack([(views[query, None] == views[gallery][labels == i]).any(axis=1)
                         for i in range(len(names))], axis=1)
    result = {'query': query, 'names': names.astype(str), 'X': scores, 'observed': observed}
    print(species, seed, len(rows), 'distribution comparisons', flush=True)
    return result


if __name__ == '__main__':
    main()
