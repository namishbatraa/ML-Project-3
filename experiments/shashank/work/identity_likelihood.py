"""Gallery-trained Bayesian identity and viewpoint likelihood features."""
import numpy as np
from scipy.linalg import eigh

from wildlife import normalize


def viewpoint_groups(values):
    groups = []
    for view in values:
        if 'left' in view:
            groups.append('left')
        elif 'right' in view:
            groups.append('right')
        else:
            groups.append(view)
    return np.asarray(groups)


def means_by_class(values, classes, count):
    totals = np.zeros((count, values.shape[1]), dtype=np.float32)
    np.add.at(totals, classes, values)
    return totals / np.bincount(classes, minlength=count).astype(np.float32)[:, None]


def log_bayes_factor(queries, prototypes, effective_counts, between):
    """Gaussian predictive log likelihood relative to an unseen identity."""
    counts = np.asarray(effective_counts, dtype=np.float32)[:, None]
    posterior_var = between / (1 + counts * between)
    posterior_mean = prototypes * (counts * posterior_var)
    predictive_precision = 1 / (1 + posterior_var)
    marginal_precision = 1 / (1 + between)
    quad = (queries * queries) @ (predictive_precision - marginal_precision).T
    linear = queries @ (posterior_mean * predictive_precision).T
    constant = np.sum(posterior_mean**2 * predictive_precision + np.log1p(posterior_var)
                      - np.log1p(between), axis=1)
    return (linear - .5 * (quad + constant)) / np.sqrt(len(between))


def appearance_channels(features, labels, gallery_view, query_view, gallery, queries):
    """Return per-identity scores for sightings, whole animals and side prototypes."""
    identities, classes = np.unique(labels[gallery], return_inverse=True)
    counts = np.bincount(classes)
    g = normalize(features[gallery])
    q = normalize(features[queries])
    center = g.mean(axis=0)
    g -= center
    q -= center
    # Learn the original feature subspace on the gallery only.
    cov = g.T @ g / len(g)
    d = min(512, len(g) - 1, cov.shape[0])
    _, basis = eigh(cov, subset_by_index=(len(cov) - d, len(cov) - 1), check_finite=False)
    g, q = g @ basis, q @ basis
    residual = g - means_by_class(g, classes, len(identities))[classes]
    # Estimate viewpoint offsets within individuals to avoid treating species
    # identity differences as viewpoint effects. Shrink sparse estimates.
    gv, qv = viewpoint_groups(gallery_view), viewpoint_groups(query_view)
    for view in np.unique(gv):
        mask = gv == view
        shift = residual[mask].sum(axis=0) / (2 * mask.sum() + 40)
        g[mask] -= shift
        q[qv == view] -= shift

    means = means_by_class(g, classes, len(identities))
    residual = g - means[classes]
    within = residual.T @ residual / max(len(g) - len(identities), 1)
    eigenvalues, vectors = eigh(within, check_finite=False)
    whitener = vectors / np.sqrt(np.maximum(eigenvalues, 0) + .30 * np.mean(eigenvalues))
    g, q = g @ whitener, q @ whitener
    means = means_by_class(g, classes, len(identities))
    # Reduce the impact of one-photo identities on the population covariance.
    weights = counts / (counts + 2)
    means_center = np.average(means, axis=0, weights=weights)
    between = ((means - means_center) * weights[:, None]).T @ (means - means_center) / weights.sum()
    strengths, rotation = eigh(between, check_finite=False)
    # Correct population covariance for observation noise in estimated means.
    noise = np.average(1 / counts, weights=weights)
    strengths = np.maximum(strengths - .6 * noise, 0) + .035
    rotation = rotation[:, ::-1]
    strengths = strengths[::-1].astype(np.float32)
    g, q = (g - means_center) @ rotation, (q - means_center) @ rotation
    means = means_by_class(g, classes, len(identities))

    channels = []
    for dims in (min(96, d), min(320, d)):
        test = q[:, :dims]
        b = strengths[:dims]
        identity = log_bayes_factor(test, means[:, :dims], np.sqrt(counts), b)
        pairs = log_bayes_factor(test, g[:, :dims], np.ones(len(g)), b)
        maxima = np.stack([pairs[:, classes == i].max(axis=1) for i in range(len(identities))], axis=1)
        channels.extend([identity, maxima])

    # An individual may have different prototypes on the two flanks.
    groups, view_classes = np.unique(np.column_stack([classes.astype(str), gv]), axis=0, return_inverse=True)
    view_means = means_by_class(g, view_classes, len(groups))
    view_counts = np.bincount(view_classes)
    dims = min(256, d)
    side = log_bayes_factor(q[:, :dims], view_means[:, :dims], np.sqrt(view_counts), strengths[:dims])
    proto_id = groups[:, 0].astype(int)
    same = qv[:, None] == groups[None, :, 1]
    flank = np.stack([side[:, proto_id == i].max(axis=1) for i in range(len(identities))], axis=1)
    same_flank = np.stack([np.where(same[:, proto_id == i], side[:, proto_id == i], -np.inf).max(axis=1)
                           for i in range(len(identities))], axis=1)
    # Missing same-view evidence is distinct from a poor similarity.
    same_flank[~np.isfinite(same_flank)] = np.nan
    channels.extend([flank, same_flank])
    return identities, np.stack(channels, axis=2).astype(np.float32)
