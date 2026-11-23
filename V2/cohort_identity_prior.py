"""Estimate label prevalence from independent cohorts of unlabeled sightings."""
import json

import numpy as np
import pandas as pd

from additional_ensemble_audit import SEED as SECONDARY
from background_sift_ranker import SOURCE, load_baseline
from episodic_ranker import anchor, placement, validate
from gallery_adaptation import domain_columns, sample_importance
from gallery_metric_modes import TEST_LIKE_SEED
from known_identity_head import novelty_fitting
from multi_retrieval import CACHE
from pose_rank_pipeline import read, verify_submission
from retrieval_refinement import SPLITS, insert_novel, prepare
from sighting_consensus import graph_groups
from sift_query_links import catalog_split
from sighting_tree import independent_mass
from wildlife import ROOT, load


def factors(pack, data, source, gallery_counts, population_strength, rounds):
    names = pack[7]
    group = graph_groups(data['neighbors'], data['links'], .974)
    _, component, sizes = np.unique(group, return_inverse=True, return_counts=True)
    confidence = source[:, :-1].max(axis=1) * (1 - source[:, -1])
    reliable = np.clip((confidence - .52) / .42, 0., 1.)
    quality = np.linspace(.88, 1.12, 3)[np.digitize(sizes[component], [2, 5])]
    weight = reliable * quality / sizes[component]
    seed = np.sqrt(np.maximum(gallery_counts, 1.))
    seed /= seed.sum()
    # Bound the prior correction to avoid self-reinforcing a single camera burst.
    prior_count = population_strength * len(names)
    ratio = np.ones(len(names))
    for _ in range(rounds):
        adjusted = source[:, :-1] * ratio
        adjusted /= np.maximum(adjusted.sum(axis=1, keepdims=True), 1e-10)
        contributions = adjusted * weight[:, None]
        total = contributions.sum(axis=0)
        ratio = (prior_count * seed + total) / (prior_count + weight.sum()) / seed
        ratio = ratio.clip(.45, 2.8)
    by_component = np.zeros((len(sizes), len(names)), dtype=np.float64)
    np.add.at(by_component, component, contributions)
    support = total - by_component[component]
    needed = np.maximum(support, 0.)
    base = np.maximum(weight.sum() - np.bincount(component, weights=weight)[component], 0.)
    return ((prior_count * seed + needed) / (prior_count + base[:, None]) / seed).clip(.45, 2.8)


def arrange(pack, before, old_known, adjustments, weight, confidence):
    proposal = old_known * adjustments**weight
    order = pack[7][np.argsort(-proposal, axis=1, kind='stable')[:, :5]].astype(before.dtype)
    result = insert_novel(order, placement(before))
    stable = old_known.max(axis=1) > confidence
    result[stable] = before[stable]
    return result


def run(train, test, frame, features, species, output):
    old_configuration = json.loads((ROOT / f'episodic_ranker_results_{species}.json').read_text())
    prior = json.loads((ROOT / 'hard_examples_results.json').read_text())['species'][species]
    current = json.loads((ROOT / 'multi_retrieval_results.json').read_text())['species'][species]['setting']
    testing = domain_columns(read(CACHE / f'{species}_test.npz'))
    dev = SPLITS[species]
    checks = (*dev, TEST_LIKE_SEED) + ((SECONDARY,) if species == 'leopard' else ())
    truth = frame.identity.to_numpy()

    def case(seed):
        gallery, query = catalog_split(train, frame, species, seed)
        data = read(CACHE / f'{species}_{seed}.npz')
        votes = read(CACHE / f'{species}_{seed}_predictions.npz')
        if seed == 'test':
            novelty = novelty_fitting(train, frame, features) if species == 'hyena' else None
            pack = prepare(train, frame, features, species, seed, prior, current, novelty)
            ids = frame.iloc[query].id
            before = np.asarray(output.set_index('id').loc[ids, 'predictions'].str.split().tolist())
        else:
            pack, before = load_baseline(train, frame, species, seed, old_configuration, data)
        assert np.array_equal(query, pack[1]['query'])
        source = independent_mass(data, votes, species, pack[7], pack[5])
        columns = np.searchsorted(pack[7], truth[gallery])
        assert np.array_equal(pack[7][columns], truth[gallery])
        counts = np.bincount(columns, minlength=len(pack[7]))
        adjusts = {strength: factors(pack, data, source, counts, strength, 6) for strength in (.5, 1.7, 4.)}
        return pack, before, anchor(pack, before), adjusts, sample_importance(domain_columns(data), testing)

    prepared = {s: case(s) for s in checks}

    def challenge(record, setting):
        pack, before, known, adjustment, weight = record
        strength, apply, cut = setting
        return arrange(pack, before, known, adjustment[strength], apply, cut)

    def describe(seed, setting):
        record = prepared[seed]
        return validate(record[0], record[1], challenge(record, setting), record[-1])

    choices = [(prior, weight, cutoff) for prior in (.5, 1.7, 4.) for weight in (.35, .65, .95) for cutoff in (.85, .95)]

    def benefit(config):
        evals = [describe(s, config) for s in dev]
        loss = min(v['candidate']['all'] - v['baseline']['all'] for v in evals)
        return sum(v['weighted_gain'] for v in evals) / len(evals) + .9 * loss

    best = max(choices, key=benefit)
    measured = {s: describe(s, best) for s in checks}
    selected = (all(item['candidate']['all'] >= item['baseline']['all'] - .5 / item['baseline']['queries']
                    for item in measured.values())
                and measured[TEST_LIKE_SEED]['weighted_gain'] > 0.
                and measured[TEST_LIKE_SEED]['candidate']['all'] > measured[TEST_LIKE_SEED]['baseline']['all'])
    report = {'selected': selected, 'setting': best, 'validation': measured}
    if selected:
        current = case('test')
        revised = challenge(current, best)
        ids = frame.iloc[current[0][1]['query']].id
        mask = test.species == species
        output.loc[mask, 'predictions'] = output.loc[mask, 'id'].map(pd.Series([' '.join(r) for r in revised], index=ids))
        report['test_first_changes'] = int((current[1][:, 0] != revised[:, 0]).sum())
    return report


def main():
    train, test, frame, features = load()
    np.random.seed(48512)
    baseline = pd.read_csv(ROOT / SOURCE)
    output = baseline.copy()
    reports = {sp: run(train, test, frame, features, sp, output) for sp in SPLITS}
    verify_submission(output, test, train)
    result = {'species': reports, 'reference': SOURCE}
    if not output.equals(baseline):
        result['candidate'] = 'submission_cohort_identity_prior.csv'
        output.to_csv(ROOT / result['candidate'], index=False)
    (ROOT / 'cohort_identity_prior_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
