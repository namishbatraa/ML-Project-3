"""Replay the view-anchor submission for paired comparison with its successor."""
import json

import numpy as np
import pandas as pd

from catalog_counterfactual import SECONDARY
from current_portfolio_forecasts import CACHE as PREVIOUS, prepare as prepare_previous
from gallery_metric_modes import TEST_LIKE_SEED
from latest_portfolio_forecasts import preserve
from portfolio_ranker import evaluate
from pose_rank_pipeline import read
from retrieval_refinement import SPLITS
from soft_gallery_em import revision
from view_anchor_adaptation import make, offer
from wildlife import ROOT, load


CACHE = ROOT / 'anchor_portfolio_forecast_cache'
REFERENCE = 'submission_view_anchor_adaptation.csv'


def prepare(train, frame, x):
    schedule = {s: (*SPLITS[s], TEST_LIKE_SEED, SECONDARY[s], 'test') for s in SPLITS}
    if all((CACHE / f'{s}_{seed}.npz').exists() for s, seeds in schedule.items() for seed in seeds):
        return
    prepare_previous(train, frame, x)
    CACHE.mkdir(exist_ok=True)
    previous = json.loads((ROOT / 'view_anchor_adaptation_results.json').read_text())['species']
    official = pd.read_csv(ROOT / REFERENCE).set_index('id')
    for species, seeds in schedule.items():
        for seed in seeds:
            key = f'{species}_{seed}.npz'
            if (CACHE / key).exists():
                continue
            data = read(PREVIOUS / key)
            base = data['before']
            setting = previous[species]
            selection = setting['selected']
            if selection:
                case = make(train, frame, x, species, seed)
                floor, amount, *parameters = setting['settings'][selection]
                base = revision(case, offer(case, floor, amount), *parameters)
                if seed != 'test':
                    observed = evaluate(case.case, base)['candidate']
                    expected = setting['validation'][selection][str(seed)]['candidate']
                    assert np.isclose(observed, expected, atol=1e-10, rtol=0)
            if seed == 'test':
                expected = official.loc[frame.iloc[data['query']].id, 'predictions']
                assert np.array_equal(expected.to_numpy(), [' '.join(row) for row in base])
            preserve(data, base, CACHE / key)
    print('Reproduced the current submission and its paired holdout MAP@5 scores', flush=True)


if __name__ == '__main__':
    train, _, frame, x = load()
    prepare(train, frame, x)
