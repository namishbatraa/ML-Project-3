"""Replay the selected specialist reranker for paired comparisons to the latest submission."""
import json

import numpy as np
import pandas as pd

from catalog_counterfactual import SECONDARY
from collaborative_ranker import CACHE as BASE, SIGNALS, actions, evidence
from gallery_metric_modes import TEST_LIKE_SEED
from portfolio_ranker import evaluate
from pose_rank_pipeline import read
from query_link_arbitration import make_predictions, revise
from retrieval_refinement import SPLITS
from wildlife import ROOT, load


CACHE = ROOT / 'latest_portfolio_forecast_cache'
REFERENCE = 'submission_joint_specialists_leopard.csv'


def preserve(archive, before, path):
    np.savez_compressed(path, **{**archive, 'before': before})


def prepare(train, frame, features):
    CACHE.mkdir(exist_ok=True)
    species = 'leopard'
    used = {sp: (*SPLITS[sp], TEST_LIKE_SEED, SECONDARY[sp], 'test') for sp in SPLITS}
    all_files = [CACHE / f'{sp}_{s}.npz' for sp, seeds in used.items() for s in seeds]
    if all(p.exists() for p in all_files):
        return
    for seed in used['hyena']:
        path = BASE / f'hyena_{seed}.npz'
        archive = read(path)
        preserve(archive, archive['before'], CACHE / path.name)
    frozen = json.loads((ROOT / f'joint_specialists_ranker_results_{species}.json').read_text())
    selected = frozen['selected']
    assert selected == 'learned' and frozen['candidate'] == REFERENCE
    setting = frozen['settings'][selected]
    development = SPLITS[species]
    load_gallery, channels = SIGNALS['joint_specialists']
    views = {s: evidence(species, s, load_gallery(train, frame, features, species, s)) for s in used[species]}
    cases = {s: actions(rows, channels) for s, rows in views.items()}
    for seed, case in cases.items():
        model = make_predictions([cases[s] for s in development if s != seed], case, seed, species)
        order = revise(case, model, setting, 'preserve_novelty')
        path = BASE / f'{species}_{seed}.npz'
        archive = read(path)
        if seed == 'test':
            official = pd.read_csv(ROOT / REFERENCE).set_index('id')
            expected = official.loc[frame.iloc[archive['query']].id, 'predictions']
            assert np.array_equal(expected.to_numpy(), [' '.join(row) for row in order])
        else:
            score = evaluate(views[seed][0], order)['candidate']
            assert np.isclose(score, frozen['validation'][selected][str(seed)]['candidate'], atol=1e-9, rtol=0)
        preserve(archive, order, CACHE / path.name)
    print('Reproduced all current-reference holdout scores and official test rankings', flush=True)


if __name__ == '__main__':
    train, _, frame, x = load()
    prepare(train, frame, x)
