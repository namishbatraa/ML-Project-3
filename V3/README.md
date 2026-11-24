# V3: V2 portfolio model + verified-evidence decision layer

The latest V3 submission, [`submission_v3_hyena_confidence.csv`](submission_v3_hyena_confidence.csv),
scored **0.86313 public MAP@5**.
It uses V3's leopard predictions and adjusts the hyena identity probabilities using
gallery frequency across query groups. Lower-confidence sightings contribute less
to the frequency estimate. The CSV has 2,791 predictions in the official test order.

The original V3 submission (`submission_v13.csv`, 2026-11-23) scored **0.86279**
public MAP@5. V2 scored 0.85819.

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
./run_v3.sh                             # writes submission_v13.csv
```
The final step checks 2,791 rows in test order, five distinct labels per image and species-consistent labels.

## Compliance
Only the provided global descriptors, SIFT keypoints/descriptors, species and viewpoint are used; no images,
external data or pretrained models. Models: PCA, nearest-neighbour retrieval, scratch-trained MLP, LightGBM,
SIFT ratio-test matching and RANSAC (OpenCV only for matching/verification of the provided keypoints).
