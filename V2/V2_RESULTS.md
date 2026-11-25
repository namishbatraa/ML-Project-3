> **Earlier development notes.** The submitted V2 is `submission_joint_specialists_leopard.csv` (public MAP@5 0.85819); see [README.md](README.md). Files recommended below were superseded.

# V2 results

Recommended upload: `submission_v2.csv`. Original `submission.csv` is preserved.

On identical query sets, the submitted V1 settings score 0.88127 and V2 identity-grouped out-of-fold predictions score 0.88962. V2 improves each of the six species/seed comparisons in `v2_comparison.csv`. These are development results, not hidden test scores.

V2 combines a gallery-fitted linear metric, multiple-gallery-match evidence and gradient-boosted confidence ranking for known identities and new_individual. It changes the first prediction on 291 test rows. All 2,791 rows pass ID-order, species and five-unique-prediction checks.

A more complex tree model did not give a material, consistent improvement, so the simpler V2 is recommended. The optional submission_v2_tuned.csv is not the recommended upload.

The additional simulation scores about 0.904; it shares the underlying identities with meta-model training simulations and is not an independent identity-disjoint final holdout. Unsupervised global transforms and the reciprocal graph use the full supplied feature pool. See README_V2.md for validation limitations and reproducibility.

The user-reported V1 public leaderboard score is 0.80. V2 has not been uploaded; its leaderboard score is unknown. A 0.90+ test score has not been established.
