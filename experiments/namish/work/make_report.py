"""Builds report.ipynb (the project's final report notebook) in the repository root."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C.append(md("""# Wildlife Re-Identification: ML Project 3 (team Nashta)

Namish Batra, Shashank Kumar, Tarandeep Singh Wadhwa

**Task.** For each test photo of a spotted hyena or a leopard, name the individual animal: up to five guesses from the
training catalogue, or `new_individual` for an animal not in it. Scored with MAP@5 (1 for a correct first guess, 1/2 for
second, ... 1/5 for fifth, 0 if absent). 7,163 training photos (identity, species, viewpoint); 2,791 test photos
(1,217 hyenas, 1,574 leopards). Leaderboard: public = 30% of the test photos, private = the other 70%.

**Inputs.** Only the provided features: MiewID global descriptors (2,152 numbers per photo) and SIFT keypoints
(up to 500 per photo). Only the permitted model families are used (no pretrained models, no deep-learning frameworks,
no external data).

| Version | Public MAP@5 | Idea |
|---|---|---|
| V1 | 0.80558 | Scratch MLP + random forest on 33 hand-built identity features |
| V2 | 0.85819 | Portfolio of feature-only specialists (likelihoods, SIFT pair evidence, MLP rankers, sighting links) |
| V3 (v30, final) | **0.86376** | Decision layer on V2: SIFT-verified evidence, LightGBM probabilities, expected-AP decisions |

This notebook contains (i) the code that regenerates the three submission files, (ii) the analysis of the
improvements, and (iii) the intermediate results behind each design decision."""))

C.append(md("""## 0. Setup
Set `WILDLIFE_DATA_DIR` to the competition folder (the one containing `reid_student_data_main/`). Regenerating a
version is switched on with its `RUN_*` flag: V1 takes minutes, V2 about 10 minutes from the saved forecasts in
`V2/portfolio_forecast_cache/`, V3 1-2 hours (SIFT matching). With the flags off, the analysis uses the submission files
committed in the repository, which the generators reproduce."""))

C.append(code("""import os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

REPO = Path.cwd()
PROJECT = Path(os.environ.get('WILDLIFE_DATA_DIR', Path.home() / 'Downloads' / 'projectwild3'))
MAIN = PROJECT / 'reid_student_data_main'
OUT = REPO / 'outputs'; OUT.mkdir(exist_ok=True)
RUN_V1 = RUN_V2 = RUN_V3 = False
NEW = 'new_individual'

def run(cmd, cwd=REPO, env=None):
    print('$', cmd)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd, env={**os.environ, **(env or {})})"""))

C.append(md("""## 1. Regenerating the three submissions
**V1** (`V1/MLP+RF.py`): per species, a scratch-trained MLP (64-32 hidden units, ReLU, dropout, L2, identity-grouped
early stopping) and a random forest (100 trees, depth 12) score each candidate identity from 33 features
(descriptor / PCA / linear-metric similarities, gallery and viewpoint statistics, SIFT evidence, ridge scores,
nearest-neighbour votes). Identity scores are mixed 75/25 (hyena) and 50/50 (leopard) MLP/RF; a separate random forest
estimates `new_individual`."""))
C.append(code("""V1_CSV = REPO / 'V1/ml_proj/generalization_outputs/previous_mlp_rf_submission/submission_previous_mlp_rf.csv'
if RUN_V1:
    run('python V1/MLP+RF.py', env={'WILDLIFE_DATA_DIR': str(PROJECT)})
if not V1_CSV.exists():   # committed copy
    V1_CSV = REPO / 'V1/ml_proj/generalization_outputs/previous_mlp_rf_submission/submission_mlp+rf_v2.csv'
print(V1_CSV.relative_to(REPO))"""))

C.append(md("""**V2** (`V2/best.py`): candidates from several retrieval channels on the supplied descriptors; per candidate,
a Gaussian within/between-animal likelihood, SIFT ratio-test matches with geometric verification, viewpoint-aware gallery
statistics and links between photos of the same sighting; gradient boosting and scratch MLP rankers score candidates and
`new_individual`; a portfolio stage combines their forecasts per species, and for leopards a joint-specialist reranker
revises the order. `--verify` checks the output against the submitted file's SHA-256 checksum."""))
C.append(code("""V2_CSV = REPO / 'V2/submission_joint_specialists_leopard.csv'
if RUN_V2:
    run(f'python V2/best.py --data-dir "{PROJECT}" --output "{OUT/"submission_v2.csv"}" --verify')
    V2_CSV = OUT / 'submission_v2.csv'
print(V2_CSV.relative_to(REPO))"""))

C.append(md("""**V3** (`V3/run_v3.sh`, final file from `V3/build_v30.py`): a decision layer on top of V2's ranking.
1. Candidates: V2's top animals plus extra candidates from V3's own similarity spaces.
2. SIFT verification: RootSIFT, ratio test, one-to-one matches and affine RANSAC with scale and spread checks, against up
   to 20 catalogue photos per candidate.
3. Verified chains: evidence through other test photos SIFT-verified to show the same animal.
4. Two LightGBM models: P(new animal) per photo and P(this animal | known) per candidate.
5. Expected-AP decision: an alternative ordering replaces V2's only if its expected MAP@5 is higher by more than 0.05.
6. v30: more regularised trees, no "new_individual first" moves, and known animals re-ordered by P(animal | known) with
   `new_individual` kept in its slot (hyenas: only this re-ordering)."""))
C.append(code("""V3_CSV = REPO / 'V3/submission_v30.csv'
if RUN_V3:
    run('sh run_v3.sh', cwd=REPO / 'V3', env={'WILDLIFE_DATA': str(MAIN), 'WILDLIFE_WORK': str(OUT / 'v3_work'),
                                              'WILDLIFE_OUT': str(OUT), 'SHASHANK_DIR': str(REPO / 'V2')})
    V3_CSV = OUT / 'submission_v30.csv'
print(V3_CSV.relative_to(REPO))"""))

C.append(md("## 2. Submission checks and how the versions differ on the test set"))
C.append(code("""test = pd.read_csv(MAIN / 'test.csv') if (MAIN / 'test.csv').exists() else None
subs = {name: pd.read_csv(p).set_index('id').predictions for name, p in [('V1', V1_CSV), ('V2', V2_CSV), ('V3', V3_CSV)]}
species = (test.set_index('id').species if test is not None
           else pd.Series(['hyena' if 'HYE' in ' '.join(subs['V2'][i].split()) else 'leopard' for i in subs['V2'].index],
                          index=subs['V2'].index))
for name, s in subs.items():
    lists = s.str.split()
    assert len(s) == 2791 and lists.map(len).eq(5).all() and lists.map(lambda l: len(set(l)) == 5).all(), name
print('all three files: 2,791 rows, five distinct guesses per photo')

first = pd.DataFrame({n: s.str.split().str[0] for n, s in subs.items()})
rows = []
for sp in ['hyena', 'leopard']:
    f = first[species.reindex(first.index) == sp]
    rows.append({'species': sp, 'photos': len(f),
                 **{f'{n}: new first': f'{(f[n] == NEW).mean():.1%}' for n in subs},
                 'first guess V1 vs V2 differ': f'{(f.V1 != f.V2).mean():.1%}',
                 'first guess V2 vs V3 differ': f'{(f.V2 != f.V3).mean():.1%}'})
pd.DataFrame(rows).set_index('species')"""))

C.append(md("""**Reading the table.** V1 puts `new_individual` first for about half of all photos; V2 and V3 do so for about a
third, and their first guesses differ from V1's on 19% of photos. V3 changes V2's first guess on 7.1% of leopards and
0.5% of hyenas; the rest of its gain comes from re-ordering guesses 2-5."""))
C.append(md("## 3. Public scores across versions"))
C.append(code("""scores = pd.Series({'V1': 0.80558, 'V2': 0.85819, 'V3 (v13)': 0.86279, 'V3 (v30, final)': 0.86376})
ax = scores.plot.bar(color=['#9aa7b8', '#6b8fb5', '#3d6f9e', '#1f4e79'], rot=0, figsize=(7, 3.5))
ax.set_ylim(0.79, 0.87); ax.set_ylabel('public MAP@5')
for i, v in enumerate(scores): ax.text(i, v + 0.001, f'{v:.4f}', ha='center')
plt.title('Public leaderboard score per version'); plt.tight_layout(); plt.show()
print((scores.diff().dropna()).round(5).to_string())"""))

C.append(md("""## 4. Validation: how we decided what to keep
**Leak-free folds.** All model fitting uses folds grouped by identity, so an animal's other photos are never in the
training part of a fold. Early versions that split by photo overrated themselves, because photos of the same animal from
the same sighting are near-duplicates.

**Test-like splits.** The test set holds out whole sightings: only 7% of leopard test photos have a near-duplicate in the
training set, against 33% between training photos. V2's 10 test-like splits (5 per species) simulate this, with weights
that make validation queries resemble test photos. They reproduce the public scores closely (V2: 0.857 vs 0.858 public;
v13: 0.865 vs 0.863).

**Ship rule.** A change is kept only if it improves most splits, with the decision margin fixed in advance, and it is
re-checked with fresh random seeds. Its effect on the test set (how many first guesses change, how often
`new_individual` comes first) must also look like its effect on validation.

**V3 results on the test-like splits** (`V3/exp_v30.py`; MAP@5 per species, mean over the 5 splits):

| Species | V2 | v13 | v30 | v30 vs v13, seeds 0-2 | fresh seeds 3-5 |
|---|---|---|---|---|---|
| Leopard | 0.8799 | 0.8886 | 0.8917 | +0.0031, 5/5 splits | +0.0039, 5/5 splits |
| Hyena | 0.8545 | 0.8545 | 0.8575 | +0.0031, 5/5 splits | +0.0031, 5/5 splits |"""))

C.append(md("""## 5. What each part of the V3 layer contributes (ablation)
Each part removed in turn, everything else unchanged; leopard MAP@5 change on the test-like splits (v13 layer):

| Removed | Change | Splits better |
|---|---|---|
| Moving a verified known animal ahead of `new_individual` | -0.0101 | 0/5 |
| SIFT verification features | -0.0072 | 0/5 |
| V2's own scores as features | -0.0050 | 0/5 |
| Verified chains | -0.0040 | 0/5 |
| Similarity spaces, viewpoint, test-photo links | within ±0.0006 | noise |
| Moving `new_individual` to first place | **+0.0010** (fresh seeds +0.0012) | 4/5 |

The last row is the first v30 change: on validation the layer's "new first" moves were right only 27% of the time
(121 moves: 33 helped, 55 hurt), while its "known animal first" moves helped 212 times and hurt 108.
Repeating the ablation on v30 (both species) found no further removal that improves both species consistently."""))

C.append(md("""## 6. Error analysis
Where v30 still loses points, from its out-of-fold rankings on the test-like splits:

| | Hyena | Leopard |
|---|---|---|
| MAP@5 | 0.858 | 0.892 |
| Top-1 accuracy | 0.795 | 0.847 |
| Top-5 accuracy | 0.947 | 0.946 |
| Points lost per photo | 0.142 | 0.108 |
| ... answer not among the five guesses | 0.053 | 0.054 |
| ... answer in the list but not first | 0.090 | 0.055 |
| ...... of which a known animal ranked behind `new_individual` | 0.057 | 0.037 |
| New animals missed entirely | 0 | 0 |

* About 94% of photos already have the right answer among the five guesses; the remaining loss is mostly **ordering**.
* The largest single loss is **a known animal ranked behind `new_individual`**, larger for hyenas. Hyena coats give SIFT
  less to work with (strong-match precision 0.92 for hyenas vs 0.98 for leopards), so there is less evidence to overrule
  V2's "new" call.
* The rest are photos whose animal is not among our ~25 candidates at all (54% of misses): a retrieval failure (share measured on v13), typically
  a different side of the body or few keypoints."""))

C.append(md("""## 7. Experiments that did not survive the public leaderboard
| Version | Change | Validation | Public |
|---|---|---|---|
| v14 | v13's layer also applied to hyenas (regularised) | hyenas +0.004 | 0.86248 |
| v17 | pooling evidence across test photos of the same animal | large gain | 0.85421 |
| v27 | cluster vote (Chinese Whispers) for hyenas | positive | below v13 |
| v28 | v13 without "new first" moves | leopards +0.0010 | 0.86253 |
| v31 | v30 + hyena known/new decisions | hyenas +0.0022 | below v30 |
| v32 | v30 with leopards from models without raw similarity features | leopards +0.0019-0.0024 | below v30 |

Also tested without gain on validation: isotonic calibration, tuning the 0.05 margin, species-specific models, larger or
smaller trees beyond v30's, slower learning rate, 10 seeds, a LightGBM lambdarank ranking model, graph diffusion, query
expansion and k-reciprocal re-ranking.

**Lessons.** (1) Validation over-predicted most changes; the gap grew with the number of test rows a change touched.
(2) Every change to hyena new/known decisions failed on public (v14, v27, v31). (3) A change whose test behaviour
differed from validation (v32: `new_individual` first more often on test, less often on validation) failed."""))

C.append(md("""## 8. Capabilities and limitations
* **Works well:** finding the right animal (top-5 about 94% for both species); leopards, where SIFT verification is
  reliable; conservative changes (the layer overrides V2 only with strong evidence).
* **Limitations:** the hyena known-vs-new decision; animals whose photos show a side or pose unlike their catalogue
  photos; validation that is slightly optimistic for the real test; a long pipeline (V3 depends on V2's caches and
  takes 1-2 hours to rebuild)."""))

C.append(md("""## 9. Contributions
| Member | Contribution |
|---|---|
| Tarandeep Singh Wadhwa | V1: MLP + random forest pipeline, 33 vs 53 feature study, gradient boosting comparison |
| Shashank Kumar | V2: portfolio of specialists, test-like validation splits; later V3 experiments on hyena and leopard ordering |
| Namish Batra | V3: decision layer (v13, v30), SIFT verification and chains, ablations and error analysis, report and repository documentation |

All 30 Kaggle uploads with date, member, score and tag: `SUBMISSIONS.md`; contributions: `CONTRIBUTIONS.md`."""))

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
Path('/home/claude/ml-project-3/report.ipynb').write_text(nbf.writes(nb))
print('written', len(C), 'cells')
