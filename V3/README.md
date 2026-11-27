# V3: V2 portfolio model + verified-evidence decision layer

**Latest V3 submission: v34p, public Kaggle MAP@5 0.87449** (`submission_v34p_viewpoint_pooling.csv`, 2026-11-27).
Previous: v34, 0.86902 (`submission_v34.csv`, 2026-11-27); v30, 0.86376 (`submission_v30.csv`, 2026-11-26).
First V3 submission: v13, 0.86279 (`submission_v13.csv`, 2026-11-23). V2 alone: 0.85819.

## Idea
V2 (the portfolio model in `../V2`) is the strongest single model on the realistic test-like validation
splits. Its main remaining error is calling known animals `new_individual`: on its own validation splits,
0.083 of the 0.128 lost MAP per query comes from known animals placed behind `new_individual`.

V3 keeps V2's rankings and adds a decision layer (v13: **leopards** only; extended to both species in v30 and v34) that
reconsiders the order of `new_individual` and the best known candidate, using evidence V2 does not use:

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

## v34: LNBNN keypoint evidence and extra similarity spaces (public 0.86902)
v30's main remaining error is the same as V2's: known animals seen in a different encounter, where the global
descriptors are far apart and pairwise SIFT against the 20 most similar catalogue photos finds nothing. v34 adds
one-vs-many keypoint matching and further gallery-fitted similarity spaces:

1. **LNBNN** (`lnbnn_build.py`, `lnbnn.py`; HotSpotter-style local naive-Bayes nearest neighbour): every RootSIFT
   descriptor of a photo finds its 50 nearest descriptors among all training photos of the species (faiss-cpu IVF).
   Each descriptor votes for gallery photos/animals among its 10 nearest gallery descriptors, weighted by how much
   closer they are than the 11th ("background") neighbour. Scores per animal: identity-level, image-level (best single
   photo), strict K=3, background-suppressed (margin to the nearest *other* animal, so keypoints shared by several
   animals count ~0) and a cross-animal ratio test. The split's gallery is masked at scoring time and the query never
   matches itself, so validation stays leak-free.
2. **LNBNN candidates**: the top 5 animals by image-level LNBNN that neither V2 nor our retrieval proposed become extra
   candidate rows, so `reorder_known` and the expected-AP layer can promote them.
3. **LNBNN-guided SIFT with a camera-trap background check** (`sift_bg.py`): for the candidates that matter (V2's top 3,
   LNBNN's top 3, our SIFT top 3, all new rows) the 2 best LNBNN photos and 2 best cosine photos are verified with the
   same RANSAC matcher. Matches with almost no rotation (< 0.5 deg) whose inliers cover a small patch (< 0.25 of the
   photo) are static scenery/overlays from the same camera, not the animal, and count as 0 ("clean" inliers).
4. **More gallery-fitted similarity spaces** (`v34_extra.py`): full 2152-dim
   within-identity whitening, PCA(512)-LDA, a hubness-corrected cosine (minus each gallery photo's mean similarity to
   other animals) and k-reciprocal re-ranking; per-candidate similarity/rank/gap features, and the top 3 animals in the
   whitened and LDA spaces become candidates too. Plus a transductive neighbour feature: how strongly the 5 most
   similar other query photos match the candidate by LNBNN (no labels).
5. **Decision** (`exp_v34.py`, `build_v34.py`): v30's LightGBM models with these features added. Three rules are
   compared per species against v30 on the same 10 splits with identity-grouped folds and two seed sets; a rule is
   used only if it improves the mean on both seed sets and at least 4 of 5 splits each (fixed before running),
   otherwise that species keeps v30 exactly. The choice is written to `v34_choice.json` and read by the build.

Results (`exp_v34.py`, same 10 test-like splits, identity-grouped folds; v30 recomputed in the same run and
reproduced byte-for-byte): truth among candidates for known queries 0.9597 -> 0.9662; P(new) AUC 0.9396 -> 0.9431.

| Species | rule chosen | v30 | v34 (seeds 0-2) | splits improved | fresh seeds 3-5 |
|---|---|---|---|---|---|
| Leopard | expected-AP layer, no new-first | 0.8917 | 0.9025 (+0.0108) | 5/5 (worst +0.0070) | +0.0101, 5/5 |
| Hyena | expected-AP layer with new-first | 0.8575 | 0.8618 (+0.0042) | 5/5 (worst +0.0015) | +0.0023, 4/5 |

On the test set the first answer changes for 74 of 1,574 leopards and 49 of 1,217 hyenas (`submission_v34.csv`).
Run with LNBNN_NPROBE=16 (the default).

Steps 11-14 of `run_v3.sh`. Extra requirement: `faiss-cpu` (classical nearest-neighbour search on the provided descriptors).

## v34p: viewpoint coverage and linked-photo pooling on top of v34 (public 0.87449)
Two additions to v34, both from Shashank's experiments (`experiments/shashank`):

1. **Viewpoint coverage** (`vpfeat.py`). For each candidate:
   - how its catalogue covers the query's viewpoint: photos with the same viewpoint, the same flank and the opposite flank;
   - whether the query's flank is missing from it entirely.

   For each query: its viewpoint, and whether V2's top animal and the other candidates lack its flank.

   Most remaining errors are queries showing a flank that the true animal's catalogue does not contain. These features let the model distinguish weak evidence because it is another animal from weak evidence because this flank was never photographed. On v30 alone they gave no gain (see Lessons); with v34's LNBNN evidence they do.
2. **Linked-photo pooling** (`pool34.py`). P(new) and P(animal) are averaged over strongly linked test photos before v34's rule is applied:
   - a link is ≥ 15 SIFT inliers or a global cosine ≥ 0.5 between two query photos (about 99% are the same animal);
   - each photo keeps weight 1 and each neighbour gets 0.5.

v34's rules are unchanged: the expected-AP layer for leopards, and the layer with new-first moves for hyenas. `build_v34p.py` takes a row from this build only where a rebuild of v34 makes the same decision (first answer and `new_individual` slot) as `submission_v34.csv`. That holds for 2,756 of 2,791 rows.

Results (`exp_v34p.py`, same 10 test-like splits and identity-grouped folds as `exp_v34.py`). v34 is rebuilt in the same run: leopard +0.0102 and hyena +0.0039 over v30.

| Species | v34 (seeds 0-2) | v34p (seeds 0-2) | splits improved | fresh seeds 3-5 |
|---|---|---|---|---|
| Leopard | 0.9021 | 0.9053 (+0.0031) | 5/5 (worst +0.0013) | +0.0034, 5/5 |
| Hyena | 0.8609 | 0.8668 (+0.0059) | 5/5 (worst +0.0013) | +0.0072, 4/5 |

Each part on its own (seeds 0-2 / 3-5):

| Part | Leopard | Hyena |
|---|---|---|
| Pooling | +0.0016 / +0.0018 | +0.0021 / +0.0028 |
| Viewpoint coverage | +0.0016 / +0.0013 | +0.0034 / +0.0047 |

First-answer changes on validation (`exp_v34p_changes.py`):

| Change | Leopard: v34p right vs v34 right | Hyena: v34p right vs v34 right |
|---|---|---|
| animal → new | 62% vs 25% | 59% vs 25% |
| new → animal | 38% vs 38% | 55% vs 23% |

On the test set, against `submission_v34.csv`:
- leopards: 26 first answers change (10 animal → new, 5 new → animal);
- hyenas: 25 first answers change (17 animal → new, 1 new → animal).

Steps 15-16 of `run_v3.sh`.

## Lessons recorded during development
* Evaluation leak: simulated splits reuse the same photos; split-grouped cross-validation let the ranker memorise
  photos. Identity-grouped folds fixed it (see `hardeval.py`, `oof.py`). Only leak-free results are reported here.
* A degenerate-RANSAC bug (transforms collapsing to a point counted as inliers) was fixed: strong-match precision
  rose from 0.42 to 0.92 (hyena) and 0.80 to 0.98 (leopard).
* Tried and rejected (no leak-free gain): encounter-aware metric learning, collaborative representation,
  bag-of-visual-words, viewpoint-coverage features (on v30; on top of v34 they help, see v34p), per-species rankers, a third propagation stage,
  exhaustive SIFT against every catalogue photo (finds only 4% extra matches).

## Reproduce
```sh
pip install -r requirements.txt
export WILDLIFE_DATA=/path/to/data      # train.csv, test.csv, miewid_*, sift_features_*.npz/ folders
export SHASHANK_DIR=../V2               # V2 outputs: portfolio_forecast_cache/, latest_portfolio_forecast_cache/,
                                        # submission_joint_specialists_leopard.csv
./run_v3.sh                             # writes submission_v13.csv, submission_v30.csv, submission_v34.csv
                                        # and submission_v34p_viewpoint_pooling.csv
```
The final step checks 2,791 rows in test order, five distinct labels per image and species-consistent labels.

## Compliance
Only the provided global descriptors, SIFT keypoints/descriptors, species and viewpoint are used; no images,
external data or pretrained models. Models: PCA, nearest-neighbour retrieval, scratch-trained MLP, LightGBM,
SIFT ratio-test matching and RANSAC (OpenCV only for matching/verification of the provided keypoints), and (v34) LNBNN
nearest-neighbour keypoint voting with faiss-cpu on the provided descriptors.
