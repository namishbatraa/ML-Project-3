# Wildlife Re-Identification (ML Project 3, team Nashta)

Namish Batra, Shashank Kumar, Tarandeep Singh Wadhwa

For each test photo of a spotted hyena or a leopard, rank up to five training identities or `new_individual`
(MAP@5). Only the provided MiewID descriptors, SIFT keypoints, species and viewpoint are used.

| Version | Public MAP@5 | Folder | Idea |
|---|---|---|---|
| V1 | 0.80558 | `V1/` | Scratch MLP + random forest on 33 identity features |
| V2 | 0.85819 | `V2/` | Portfolio of feature-only specialists |
| V3 (v13) | 0.86279 | `V3/` | Verified-evidence decision layer on V2 |
| V3 (v30) | 0.86376 | `V3/` | Regularised layer, known animals re-ordered |
| V3 (v34) | 0.86902 | `V3/` | + LNBNN keypoint matching and extra similarity spaces |
| **V3 (v34p, final)** | **0.87449** | `V3/` | + viewpoint coverage and pooling over linked test photos |

Also in this repository: `report.ipynb` (report notebook), `SUBMISSIONS.md` (every Kaggle upload, with tags),
`CONTRIBUTIONS.md` (who did what), `experiments/` (experimental uploads and their code).

## V1: MLP + Random Forest

V1 uses the supplied features to identify individual hyenas and leopards or predict `new_individual`.

### Experiments

1. **MLP_v1 + random forest (RF):** Compared a scratch-trained MLP, an RF and mixtures of their identity scores. A separate RF predicted whether an animal was unseen. We evaluated random, burst and viewpoint splits for both species.
2. **Joint known/new MLP:** Trained a fully connected MLP to rank known identities and `new_individual` together, then compared it with MLP_v1 on the same splits.
3. **Joint MLP + RF:** Combined the joint MLP's known-identity scores with RF scores. We tested 25% and 50% RF weights and a shared-novelty control.
4. **33 versus 53 features:** Compared both MLP + RF approaches using the original 33 features and 53 features with more detailed viewpoint relationships. The 53-feature versions did not consistently improve validation results.

5. **MLP_v1 + gradient boosting (GB):** Compared the scratch-trained MLP_v1 with a histogram gradient boosting identity ranker and tested their combinations. The two rankers share a separate gradient boosting novelty detector. The implementation is in `V1/ml_proj/generalized_reid.py` and the comparison code is `V1/ml_proj/compare_rankers.py`.

### Final V1 model

The submission generator is `V1/MLP+RF.py`. It uses the MLP_v1 + RF pipeline with **33 identity features**, trained separately for each species:

- **Hyena:** 75% MLP and 25% RF identity scores.
- **Leopard:** 50% MLP and 50% RF identity scores.
- **Unseen animals:** A separate RF estimates `new_individual`; a second RF calibrator contributes 25% of the final novelty probability.

The MLP is trained from scratch with 64 and 32 hidden units, ReLU activation, He initialization, dropout, L2 regularization and identity-grouped early stopping. The identity RF uses 100 trees, maximum depth 12 and at least 25 samples per leaf.

The model uses the supplied global descriptors, SIFT matching evidence, species, viewpoint metadata and training identity labels. Its features include descriptor, PCA and linear metric similarities; gallery and viewpoint statistics; SIFT evidence; ridge scores; and nearest-neighbour votes. The `sift_cache` folder contains precomputed SIFT matching measurements used by the pipeline.

For each test image, the model ranks up to five species-valid identities or `new_individual`. The submitted V1 MLP + RF received a **public Kaggle score of 0.80558**.

## V2: Portfolio of feature-only specialists

V2 combines many classical models trained on the supplied global descriptors, SIFT keypoints, species and viewpoints.
Candidate identities come from several retrieval channels (whitened cosine, graph label diffusion, kernel ridge,
learned linear metrics). SIFT ratio-test matching with geometric verification, viewpoint-aware gallery statistics and
links between query sightings provide further evidence. Gradient boosting and scratch-trained MLP rankers score
identity candidates and `new_individual`, and a portfolio stage combines their forecasts per species.
For leopards, a joint-specialist reranker revises the order of the final candidates.

Models are selected on test-like simulated splits of the training data with identity-grouped validation.

The final V2 rankings are produced by `V2/latest_portfolio_forecasts.py` (stages in `V2/main.py`, details in
`V2/README.md`, `V2/README_BEST.md`). Large intermediate caches are not stored in the repository; see `V2/CACHES.md`.
The submitted V2 model (`submission_joint_specialists_leopard.csv`) received a **public Kaggle score of 0.85819**.

## V3: V2 portfolio model + verified-evidence decision layer

V3 keeps V2's rankings and adds a decision layer (v13: leopards only; v30 and v34: both species). It reconsiders the order of
`new_individual` and the known candidates, using evidence V2 does not use: a second retrieval pipeline over five similarity
spaces, SIFT geometric verification (ratio test, one-to-one matching, RANSAC) for both pipelines' candidates, and
**verified chains** through SIFT-linked query photos. LightGBM estimates P(new) and P(animal | known); V2's order
changes only when expected AP improves by more than 0.05.

Validated on V2's 10 test-like splits with identity-grouped folds (no Kaggle feedback): leopards +0.0095 MAP@5
(5/5 splits improved), hyenas +0.0020 (3/5, so V2's hyena predictions are kept). 129 of 1,574 test leopards change.

The first V3 submission (`V3/build_v13.py`) received a **public Kaggle score of 0.86279**.

**v30** refines the decision layer: more regularised LightGBM, no "new_individual first" moves for leopards, and
known animals re-ordered by P(animal | known) for both species (hyenas keep V2's new/known decision). Validated
with identity-grouped folds on the same splits: +0.0031 to +0.0039 MAP@5 per species over v13, 5/5 splits for both
species on two seed sets (`V3/exp_v30.py`). Generator: `V3/build_v30.py` (run order in `V3/run_v3.sh`).
v30 received a **public Kaggle score of 0.86376**.

**v34** adds keypoint and descriptor evidence to the decision layer: LNBNN one-vs-many matching of the provided SIFT
descriptors (with LNBNN candidates and a camera-trap background check on RANSAC matches), plus gallery-fitted
within-identity whitening, PCA-LDA, hubness-corrected cosine and k-reciprocal re-ranking as extra candidate features. Validated on the same splits:
leopards +0.0108 / +0.0101 MAP@5 over v30 (5/5 splits on both seed sets), hyenas +0.0042 / +0.0023 (5/5, 4/5)
(`V3/exp_v34.py`). Generator: `V3/build_v34.py` (steps 11-14 of `V3/run_v3.sh`).
v34 received a **public Kaggle score of 0.86902**.

**v34p** adds two pieces from Shashank's experiments on top of v34:

- viewpoint-coverage features: does each candidate's catalogue show the query's viewpoint and flank?
- pooling of P(new) and P(animal) over strongly linked test photos (>= 15 SIFT inliers or global cosine >= 0.5).

Validated on the same splits:

- leopards +0.0031 / +0.0034 MAP@5 over v34 (5/5 splits on both seed sets);
- hyenas +0.0059 / +0.0072 (5/5, 4/5).

Validation: `V3/exp_v34p.py`. Generator: `V3/build_v34p.py` (steps 15-16 of `V3/run_v3.sh`).
v34p received a **public Kaggle score of 0.87449** (final submission).
