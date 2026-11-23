"""Reproduce the current reference for exact paired candidate comparisons."""
import json

import numpy as np
import pandas as pd

from catalog_counterfactual import SECONDARY
from gallery_metric_modes import TEST_LIKE_SEED
from latest_portfolio_forecasts import CACHE as PREVIOUS, prepare as prepare_previous, preserve
from mixture_gallery_em import previous_reference
from portfolio_ranker import evaluate
from pose_rank_pipeline import read
from query_residual_metric import scores
from retrieval_refinement import SPLITS
from soft_gallery_em import make, revision
from wildlife import ROOT, load


CACHE = ROOT / 'current_portfolio_forecast_cache'
REFERENCE = 'submission_query_residual_metric.csv'


def prepare(train, frame, x):
    schedule = {s: (*SPLITS[s], TEST_LIKE_SEED, SECONDARY[s], 'test') for s in SPLITS}
    targets = [CACHE / f'{s}_{case}.npz' for s in schedule for case in schedule[s]]
    if all(f.exists() for f in targets):
        return
    prepare_previous(train, frame, x)
    CACHE.mkdir(exist_ok=True)
    standard = json.loads((ROOT / 'soft_gallery_em_results.json').read_text())['species']
    deployed = json.loads((ROOT / 'query_residual_metric_results.json').read_text())['species']
    official = pd.read_csv(ROOT / REFERENCE).set_index('id')
    for species, seeds in schedule.items():
        for seed in seeds:
            key = f'{species}_{seed}.npz'
            path = CACHE / key
            if path.exists():
                continue
            cached = read(PREVIOUS / key)
            baseline, measured = cached['before'], None
            setting = deployed[species]
            if standard[species]['selected'] or setting['selected']:
                base = previous_reference(make(train, frame, x, species, seed), seed, standard[species])
                if setting['selected']:
                    floor, *choice = setting['settings'][setting['selected']]
                    baseline = revision(base, scores(base, floor), *choice)
                    if seed != 'test':
                        measured = evaluate(base.case, baseline)['candidate']
                        actual = setting['validation'][setting['selected']][str(seed)]['candidate']
                        assert np.isclose(measured, actual, atol=1e-10, rtol=0)
                else:
                    baseline = base.case.before
            if seed == 'test':
                known = official.loc[frame.iloc[cached['query']].id, 'predictions'].to_numpy()
                assert np.array_equal(known, [' '.join(x) for x in baseline])
            preserve(cached, baseline, path)
    print('Reproduced the current reference scores and official test CSV', flush=True)


if __name__ == '__main__':
    train, _, frame, x = load()
    prepare(train, frame, x)
