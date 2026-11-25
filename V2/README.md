# V2: portfolio of feature-only specialists

## Submitted V2 (start here)

| | |
|---|---|
| Submitted file | [`submission_joint_specialists_leopard.csv`](submission_joint_specialists_leopard.csv) |
| Public Kaggle MAP@5 | **0.85819** (V1: 0.80558) |
| Git tag | `v2-2026-11-21` |
| Reproduce the CSV | `python best.py --data-dir /path/to/projectwild3 --verify` |

`best.py` rebuilds the submitted CSV from the saved forecasts in `portfolio_forecast_cache/`: it refits the Ridge and
histogram gradient boosting models on the four specialist signals and assembles both species' predictions. With
`--verify` it stops unless the output matches the submitted file's SHA-256 checksum. `--rebuild-specialists`
recomputes the specialist features from the competition descriptors instead of reading their caches.
`latest_portfolio_forecasts.py` replays the same leopard reranker on the validation splits and the test set, checks
that the test rankings equal the submitted file, and writes `latest_portfolio_forecast_cache/`, which V3 reads.
Caches too large for GitHub are listed in [`CACHES.md`](CACHES.md).

**Model in brief.** Candidate animals come from several retrieval channels on the supplied descriptors (whitened
cosine, graph label diffusion, kernel ridge, learned linear metrics). Evidence per candidate includes a Gaussian
within/between-animal likelihood, SIFT ratio-test matching with geometric verification, viewpoint-aware gallery
statistics and links between query sightings. Gradient boosting and scratch-trained MLP rankers score each
candidate and `new_individual`; a portfolio stage combines their forecasts per species, and for leopards a
joint-specialist reranker revises the final order. Models are chosen on test-like simulated splits of the training
data with identity-grouped validation. The stages are described in the sections below and run through `main.py`.

**Other files.** This folder is the full development record. The other `submission_*.csv` files are candidates
that were evaluated during development, not the submitted model; `public_regression_audit.json` records the public
scores reported for uploaded files. `README_V2.md`, `V2_RESULTS.md`, `RESULTS.md`, `BEST_RESULTS.md` and
`README_BEST.md` are notes from earlier development stages, and their "recommended" files are superseded by the
file above.

---

# Development notes

Classical feature-only retrieval using the supplied 2,152-dimensional global
descriptors, SIFT descriptors, keypoint coordinates, species, and viewpoints.
No original images, external data, pretrained models, hand labels, or language
model predictions are used by the pipeline.

## Run

Use a Python environment with numpy, pandas, scipy, scikit-learn and
opencv-python. On this machine:

```sh
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 /opt/anaconda3/bin/python main.py
```

Set `WILDLIFE_DATA_DIR` to use another dataset location. It should contain
`reid_student_data_main/`, `sift_features_train.npz/`, and
`sift_features_test.npz/`. Here the latter two are extracted directories of
`*_desc.npy` and `*_xy.npy` files, despite their names.

Stages can be run independently with `--stage prepare`, `match`, `validate`,
or `submit`. Matching resumes from its saved 5,000-pair checkpoints. Preserve
the checkpoints when resuming the same dataset and candidate configuration.

## Appearance likelihood pipeline

With the existing `query_rank_cache/`, SIFT caches, and
`private_candidate_results.json`, run the latest experiments and create the
single recommended submission:

```sh
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=4 /opt/anaconda3/bin/python main.py --stage engineered
```

The pipeline fits a separate identity model for each species. It projects global
descriptors using gallery PCA, estimates within-animal and between-animal
covariance, and scores how likely a query is under each known animal relative
to the unseen-animal distribution. Scores come from individual sightings,
whole-animal prototypes, and viewpoint prototypes. Sparse prototypes shrink
toward the gallery population. An additional pair classifier uses SIFT ratio
counts, geometric inliers, viewpoint, and global similarity to measure support
across the candidate's gallery sightings.

Model selection compares the new features with the previous pipeline on the
same grouped simulations. An additional appearance holdout removes visually
nearby sightings together and withholds entire identities. Its neighbour graph
contains only that split's gallery and query pool. The cached initial whitening
still uses the supplied unlabelled feature pool. The leopard experiments also
train on two additional grouped-appearance simulations from different seeds.
These checks use training
labels and do not measure Kaggle test MAP@5.

Read `feature_pipeline_results.json` for the recommended filename, per-species
selection, metrics, and number of changed predictions. The selector checks the
Kaggle CSV header, test ID order, species, and five distinct labels per query.

## Viewpoint and SIFT verification experiments

After the engineered stage has produced its gallery caches, run:

```sh
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /opt/anaconda3/bin/python main.py --stage pose
```

For leopards, a scratch-trained scikit-learn MLP uses a gallery-only projection
and interpolations between supplied descriptors from the same identity. The
sampling prefers photos from different viewpoints. Its class scores and hidden
representation provide additional identity candidates. The secondary local
retriever weights geometric inliers less when the same keypoints support
competing identities and gives extra weight to separate gallery sightings.

The ranker comparison assigns identical identity groups to validation folds.
The first appearance split sets the mixture weight, and the second checks that
setting on another gallery and query split of the supplied training data.
`pose_sift_results.json` lists the measured scores and the recommended CSV.

## Query-level MLP ranker

With the engineered and pose caches available, run:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /opt/anaconda3/bin/python main.py --stage listwise
```

The NumPy MLP uses two fully connected ReLU layers with 64 and 32 units. It
scores identity candidates and `new_individual` with a shared head and trains
with a softmax over the candidates for each sighting. Relative evidence
features compare a candidate with the best known match for the same query.
Training uses supplied features and identity labels from gallery simulations.

The benchmark reuses the original harder split and assigns the existing and
new models identical held-out animal groups. It chooses an MLP mixture on that
split and checks the same setting on the second appearance split. These are
two simulations of the supplied training data. The final CSV and scores are
identified in `listwise_results.json`.

## Linked sighting evidence

After the listwise stage, run `python main.py --stage linked` to measure and
apply the sighting-group adjustment. The graph connects query photos using
the gallery-trained pair confidences. For a reliable group, the ranker can
borrow its strongest known-identity odds and discounts the extra chance of a
false match in larger groups. Groups with conflicting confident identities
keep their individual rankings. Validation chooses the adjustment separately
by species on the original hard split and checks it on the appearance split.
`sighting_consensus_results.json` records the scores and recommended CSV.

## Novelty under weak gallery evidence

After the linked stage, run `python main.py --stage novelty`. A separate
hyena classifier estimates novelty using gallery match margins, verified
keypoints, and gallery support across linked sightings. The adjustment blends
that probability with the listwise model only for gallery matches below the
fixed confidence threshold. It preserves the relative ordering of known IDs.
The first two checks reuse prior validation splits. Seed 69761 provides an
additional appearance holdout for the frozen rule. The result and recommended
submission path are recorded in `uncertain_novelty_results.json`.

## Known identity ranking

After the novelty stage, run `python main.py --stage identity`. The gallery
model estimates a regularized linear metric from same-identity and impostor
pairs. It also clusters each animal's gallery into appearance prototypes.
A known-only MLP uses these scores to propose an alternate identity ranking.
It leaves the position of `new_individual` unchanged for every sighting. The
existing ranking is compared with the new ranking on both grouped validation
splits, and a species changes only if the gain carries over. See
`known_identity_head_results.json` for the comparison and recommended CSV.

## Training with missing views and confusable unseen identities

After the novelty stage, run `python main.py --stage hard_examples`. The model
adds two labeled-gallery simulations. The first withholds entire viewpoints
for some known animals. The second preferentially withholds identities with
strong impostor similarities in the supplied descriptors. The ranker still
trains on the original simulations and weights the added cases separately.

The original hard split selects the candidate mixture. The second appearance
split checks the frozen choice, and a separate hyena viewpoint holdout guards
against regression. The selected species and recommended CSV are recorded in
`hard_examples_results.json`.

## Temporary gallery references

After the hard examples stage, run `python main.py --stage anchors` to test
high-confidence predictions as temporary gallery references. The pair scorer
uses labeled gallery pairs for training. An uncertain query can borrow
evidence from a predicted identity in a different sighting group after the
supplied descriptors and SIFT evidence support the match. The frozen leopard
rule preserves the rank of `new_individual` and is checked on a third
appearance split. See `confirmed_anchor_results.json` for the decision.

## Candidate union and multi-model ranking

With the previous gallery, SIFT, and anchor caches available, run:

```sh
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /opt/anaconda3/bin/python main.py --stage multi
```

Several retrieval channels propose identities independently. They use global
embeddings, appearance prototypes, SIFT descriptor pooling, verified keypoint
matches, and evidence from linked sightings. The candidate union receives
gallery and rival-relative features before boosted trees, a listwise MLP, and
pairwise ridge regression score the rankings. The evaluation uses the same
identity-grouped folds for the existing and proposed rankers. It checks the
settings from the first validation split on both the appearance holdout and
an additional species-specific holdout.

`multi_retrieval_results.json` records shortlist recall, MAP@5, and the
recommended CSV. The pipeline validates the format and species of every
prediction before writing an updated CSV.

## Method and validation

1. L2-normalized cosine retrieval, constrained to the supplied species.
2. Species-specific centered partial PCA whitening, followed by normalization.
3. Reciprocal-neighbour weighted Jaccard similarity, with unsupervised query
   expansion over the supplied feature pool.
4. SIFT nearest-neighbour ratio tests plus affine and homography RANSAC, on the
   union of top global-descriptor candidates.
5. A regularized scikit-learn histogram gradient boosting binary pair scorer,
   trained using only gallery identities. Inputs combine global similarities,
   reciprocal graph similarity, SIFT counts and inliers, and viewpoint equality.
   Missing-SIFT augmentation supports low-keypoint sightings.
6. Identity scores use the maximum gallery pair score. A validated blend combines
   the simpler global/graph/SIFT score with the learned pair log odds. A
   species-specific threshold inserts `new_individual` into the ranked five
   predictions. `selected_model.json` records the chosen settings.

Validation seeds are 42, 2026 and 123. Each split withholds all images of 15%
of identities in each species as unknown animals, plus 25% of images of other
non-singleton identities as known queries. The pair scorer sees only the
remaining gallery labels. Unlabelled global feature transformations and graphs
use the supplied feature pool, including validation and test descriptors; this
is transductive retrieval, not a claim of fully inductive validation.

Transform, graph and threshold choices are tuned on these splits. The reported
results are development validation estimates, not an untouched final holdout.
Unknown-image proportions differ by seed because identities vary in size.
Private-test MAP@5 can differ; no hidden-test score is guaranteed.
An additional split (seed 917) is evaluated with the chosen settings and
thresholds fixed. It is another split of the same training dataset, not a
separate external dataset.

## Outputs

- `submission.csv`: final Kaggle-format predictions in original test order.
- `combined_validation.csv`: per-species/per-seed development scores.
- `simple_validation.csv`, `ensemble_validation.csv`: combination comparisons.
- `audit_validation.csv`: additional split with fixed selected parameters.
- `selected_model.json`: selected species-specific weights and thresholds.
- `validation_scores_*.npz`: saved development scores for inspection.
- `final_scores_*.npz`: final identity scores, query IDs and identity names.
- `transform_validation.csv`, `graph_validation.csv`, `metric_validation.csv`:
  comparison experiments (the supervised metric experiment is optional and is
  not part of the final pair pipeline).

Submission generation checks IDs, row count, five distinct tokens, and species
consistency. Kaggle submission itself is not performed by these scripts.

After validation, regenerate the selected submission with:

```sh
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 /opt/anaconda3/bin/python finalize.py --submit
```
