# V3: V2 portfolio model + verified-evidence decision layer

**Latest V3 submission: v30, public Kaggle MAP@5 0.86376** (`submission_v30.csv`, 2026-11-26).
First V3 submission: v13, 0.86279 (`submission_v13.csv`, 2026-11-23). V2 alone: 0.85819.

## Idea
V2 (the portfolio model in `../V2`) is the strongest single model on the realistic test-like validation
splits. Its main remaining error is calling known animals `new_individual`: on its own validation splits,
0.083 of the 0.128 lost MAP per query comes from known animals placed behind `new_individual`.

V3 keeps V2's rankings and adds a decision layer for **leopards** that reconsiders only the order of
`new_individual` and the best known candidate, using evidence V2 does not use:

1. **Candidate features from a second retrieval pipeline** (`feats6.py`): five similarity spaces on the
   global descriptors (PCA-whitened cosine, within-identity whitening, Gaussian-copula rank transform with and
   without residual filtering, scratch-trained MLP), identity centroids, viewpoint agreement, and **SIFT geometric
   verification** (RootSIFT, ratio test, one-to-one matching, RANSAC similarity transform with a sane-scale check)
   against up to 20 catalogue photos per candidate. SIFT is also filled in for V2's candidates (`decision_data.py`).
2. **Verified chains** (`chainfeat.py`): SIFT-verified links between query photos (`make_links.py`); if photo A
   cannot be matched to the catalogue but is linked to photo B that is verified as animal X, A inherits that evidence.
3. **Decision rule** (`decision.py`): LightGBM estimates P(new) per query and P(animal | known) per candidate.
   For each query the expected AP of V2's order is compared with "best known candidate first" and
   "new_individual first"; V2's order is changed only if expected AP improves by more than **0.05**.

## Validation (no Kaggle feedback used)
All choices were made on V2's 10 test-like simulated splits (5 per species), where V2 scores close to its public
score. Folds are grouped by animal identity, so animals being evaluated never appear in training. The 0.05 margin
and the acceptance rule (improve at least 4 of 5 splits for a species) were fixed before evaluation.

| Species | V2 | V2 + decision layer | Splits improved | Used |
|---|---|---|---|---|
| Leopard | 0.8778 | **0.8873** (+0.0095) | 5/5 (worst +0.0013) | yes |
| Hyena | 0.8574 | 0.8594 (+0.0020) | 3/5 | no (V2 kept) |

New-animal detection AUC: 0.938 (V2's own probability: 0.933). On the test set 129 of 1,574 leopard predictions
change. A simpler rule (move a strongly verified leopard to first place when V2 says new; `exp_override.py`) gave
+0.0042 on validation and 0.85839 public; the learned decision layer replaced it.

## v30: three changes to the decision layer
An ablation of v13's layer (each part removed in turn) and a round of untried modifications, all on the same
test-like splits with identity-grouped folds, found three changes that improve both species:

1. **More regularised LightGBM** (`P_V30` in `decision.py`: 15 leaves, at least 80 rows per leaf instead of 31 / 40).
2. **Leopards: the "new_individual first" option is removed.** On validation, the layer's moves of
   `new_individual` ahead of a known animal were right only 27% of the time (121 moves: 33 helped, 55 hurt).
3. **Known animals re-ordered by P(animal | known)** (`reorder_known`), with `new_individual` kept in its slot.
   For hyenas this is the only change: V2's new/known decision is kept, only the order of known animals changes.

| Species | V2 | v13 | v30 | v30 vs v13, seeds 0-2 | fresh seeds 3-5 |
|---|---|---|---|---|---|
| Leopard | 0.8799 | 0.8886 | 0.8917 | +0.0031, 5/5 splits (worst +0.0019) | +0.0039, 5/5 (worst +0.0018) |
| Hyena | 0.8545 | 0.8545 | 0.8575 | +0.0031, 5/5 splits (worst +0.0011) | +0.0031, 5/5 (worst +0.0010) |

`exp_v30.py` reproduces this table. On the test set the first answer changes for 111 of 1,574 leopards and 6 of
1,217 hyenas; most other changes reorder slots 2-5. Public score 0.86376 (v13: 0.86279).
Tested without gain: isotonic calibration of the probabilities, tuning the 0.05 margin, separate leopard-only or
hyena-only models, larger trees, a slower learning rate, 10 seeds instead of 3, removing feature groups.

## Lessons recorded during development
* Evaluation leak: simulated splits reuse the same photos; split-grouped cross-validation let the ranker memorise
  photos. Identity-grouped folds fixed it (see `hardeval.py`, `oof.py`). Only leak-free results are reported here.
* A degenerate-RANSAC bug (transforms collapsing to a point counted as inliers) was fixed: strong-match precision
  rose from 0.42 to 0.92 (hyena) and 0.80 to 0.98 (leopard).
* Tried and rejected (no leak-free gain): encounter-aware metric learning, collaborative representation,
  bag-of-visual-words, viewpoint-coverage features, per-species rankers, a third propagation stage,
  exhaustive SIFT against every catalogue photo (finds only 4% extra matches).

## Reproduce
```sh
pip install -r requirements.txt
export WILDLIFE_DATA=/path/to/data      # train.csv, test.csv, miewid_*, sift_features_*.npz/ folders
export SHASHANK_DIR=../V2               # V2 outputs: portfolio_forecast_cache/, latest_portfolio_forecast_cache/,
                                        # submission_joint_specialists_leopard.csv
./run_v3.sh                             # writes submission_v13.csv and submission_v30.csv
```
The final step checks 2,791 rows in test order, five distinct labels per image and species-consistent labels.

## Compliance
Only the provided global descriptors, SIFT keypoints/descriptors, species and viewpoint are used; no images,
external data or pretrained models. Models: PCA, nearest-neighbour retrieval, scratch-trained MLP, LightGBM,
SIFT ratio-test matching and RANSAC (OpenCV only for matching/verification of the provided keypoints).
