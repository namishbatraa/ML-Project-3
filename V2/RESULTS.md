> **Earlier development notes.** The submitted V2 is `submission_joint_specialists_leopard.csv` (public MAP@5 0.85819); see [README.md](README.md). Files recommended below were superseded.

# Results

Final file: `submission.csv` (2,791 test rows; five distinct species-consistent predictions per row).

- Selected development MAP@5, pooled across three splits: 0.90163.
- Additional fixed-settings split (seed 917): 0.86349.
- Hidden-test / Kaggle score: not measured. No Kaggle submission has been made.

The additional split is materially weaker, so 0.90+ test MAP@5 is not established. Model and threshold selection used the three development splits; their scores are optimistic development estimates. Unsupervised transforms and graph construction use the supplied feature pool, including unlabelled test descriptors.

Only permitted classical models operate on the provided feature files. The output labels are generated programmatically from model scores.

Reproduce using `main.py`; see `README.md` for steps and details.
