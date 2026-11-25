> **Earlier development notes.** The submitted V2 is `submission_joint_specialists_leopard.csv` (public MAP@5 0.85819); see [README.md](README.md). Files recommended below were superseded.

# Additional retrieval experiments and one recommended submission

`submission_best.csv` is the single recommended output of the additional
experiments. Original `submission.csv` and `submission_v2.csv` are preserved.
Intermediate `*_candidate.csv` files are experiments, not extra upload requests.

## New signals

- V3 adds mutual-neighbour graph label diffusion at three propagation strengths,
  gallery-fitted linear kernel ridge classifiers with two regularizers, and a
  degree-two polynomial kernel ridge classifier. Labels enter only through the
  simulated gallery. Candidate pools are expanded with their nearest identities.
- V4 learns a regularized within-identity linear Mahalanobis projection from each
  gallery and rebuilds a reciprocal similarity graph in the projected space.
  Its reciprocal similarity and two label-diffusion channels augment V3's
  candidate features.
- Species-specific probability ensembles combine V2, V3 and V4 rankers.

All methods operate on the supplied global descriptors, SIFT matching outputs,
species and viewpoints. Libraries remain within the supplied competition rules.
No images, external data, pretrained models or hand labels are used.

## More stringent graph check

The existing transductive development graphs include all supplied unlabelled
descriptors. For the additional seed 6300 check, the graph contains only the
simulated gallery and query images. Unused held-out sightings and the actual test
set are excluded from its graph topology. The pre-existing unsupervised global
feature transform still uses the full supplied feature pool.

When scoring this additional check, the confidence ranker is fitted without any
simulated training query records belonging to the animal identities in the
evaluated fold. Gallery labels for known query identities remain available to
the underlying metric and retrieval models, as they would at test time.

The final probability mixture is chosen from a small fixed grid using the
identity-grouped development MAP@5, subject to not reducing the graph-isolated
check by more than 0.001 relative to V2. Since these checks influence selection,
they are development results, not an untouched final holdout or a hidden-test
estimate. A private leaderboard score above 0.90 is not guaranteed.

## Reproduce

V1/V2 preparation caches are required. In order:

```sh
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /opt/anaconda3/bin/python improve_v3.py --build
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /opt/anaconda3/bin/python audit_v3.py
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /opt/anaconda3/bin/python metric_graph_v4.py --build
OPENBLAS_NUM_THREADS=2 /opt/anaconda3/bin/python select_submission.py
```

Candidate-feature caches make interrupted builds resumable. Preserve settings
when reusing caches. `best_model_selection.json` records selected weights and
development comparisons. Submission generation verifies original test ID order,
five distinct labels per image and species consistency.

Only `submission_best.csv` needs to be considered for the next Kaggle upload.
The scripts do not submit to Kaggle or consume the daily submission allowance.
