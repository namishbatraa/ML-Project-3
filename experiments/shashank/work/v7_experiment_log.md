# V7 wildlife retrieval experiments

The team reported a Kaggle public MAP@5 of **0.86335** after uploading `submission_v7_catalog_consensus.csv`, up **0.00022** from its reported V3 score of 0.86313. The team reported a matching V3 and V4 public result.

## Results

Validation pools ten historical species-specific catalogs, weighting each catalog equally within species and weighting the two species by their official test counts. The 11,312 query appearances cover 6,025 distinct training photographs and 512 animals. The harder catalog is seed 73991. The secondary check uses hyena seed 69761 and leopard seed 8881.

| Fixed experiment | Question | Pooled MAP@5 | Decision |
| --- | --- | ---: | --- |
| Three-seed V3 reference | How does the last numerically confirmed public model score locally? | 0.876547 | Public baseline |
| V4 leopard tail | How does the previous submission score on identical queries? | 0.877272 | Primary comparison |
| Hyena three-seed head and catalog model | Does combining their known-animal probabilities improve lower ranks? | 0.877883 | Include. It helped all four usable hyena catalogs. |
| Same blend transferred to leopard | Does the original catalog model correct overconfident reranking? | 0.877520 | Include. The standalone leopard effect is uncertain, but four of five catalogs and both stress checks improved. |
| Leopard prevalence inferred from other sightings | Do animals confidently seen elsewhere deserve more prior mass? | 0.877260 | Omit. Twenty historical edits produced one loss and no wins. |
| Local kernel classifier | Can a query-specific classifier distinguish its nearest rival animals using gallery examples? | 0.877268 | Omit. Of 231 edits, one lost credit and the rest were neutral. |
| Hyena first-choice and lower-rank changes | Can the same blend also correct novelty decisions? | 0.877918 | Omit the first-choice rule. It gained 23 correct first choices and lost 24, with a decline on the hard check. |
| Pool from highly confident matching neighbors | Can a confident sighting settle ambiguous rankings within its group? | 0.877547 | Omit. The official rankings reproduced V4. |
| Agree on a first choice within a validated near-duplicate group | Can multiple sightings jointly resolve a disagreement within their top two? | 0.877700 | Include where the blend retains the two compared candidates. Its standalone interval included zero. |
| Hyena and leopard lower-rank blends | Can the two contributions transfer together? | 0.878132 | Combine with the validated group decision. |
| Final combination | Does the full policy improve both existing checks? | **0.878560** | Selected. |

The final combination scored **0.867584** on the harder check and **0.900806** on the secondary check. V4 scored **0.866262** and **0.899796** respectively. Across all catalogs, 72 validation appearances gained reciprocal-rank credit and 34 lost credit. First place improved on 17 and regressed on 8. On the other changed rankings the correct animal retained its reciprocal-rank credit.

The paired 95% animal-bootstrap interval for the pooled V7 minus V4 difference is **+0.000465 to +0.002167**. This conditional interval describes sampling variation on historical catalogs used in prior development. It does not account for selecting experiments on those catalogs. A sensitivity check weighted historical rows by unlabeled official query difficulty and gave 0.883970 versus 0.882429. The domain classifier reached held-out AUC of 0.86 for hyenas and 0.84 for leopards, indicating observable differences between historical and official sightings. Neither estimate supplies a private leaderboard score.

## Model and audit

The per-species blend gives 60% weight to the known-identity probabilities of the three-seed boosted model and 40% to the full-catalog model. For hyenas the latter includes the shipped catalog transport correction. A minimum expected reciprocal-rank improvement governs rearrangement of lower-ranked named animals. The separate graph decision groups reciprocal nearest neighbors from supplied descriptors. Same-animal edge thresholds are fitted and checked on separate components of the labeled gallery before applying the rule to an unlabeled cohort. A vote can swap the first two predictions only when both models still have the exact two candidates that the vote compared. This retained one official first-place swap. A second proposed swap had a different runner-up after blending.

One historical hyena feature reconstruction reintroduced 25 opposite-side gallery photos that the intended split withheld. The hyena blend uses the prior ranking for every query in that episode. The final consensus also abstains there. A separate fifth-place cross-view experiment received four of its five incremental wins over the blend on that episode. It was excluded from the final release.

All 2,791 IDs follow official test order. Each row contains five distinct, species-valid predictions, counting `new_individual` as valid. Against V4 there are 289 changed hyena rankings, 108 changed leopard rankings and one changed first choice. Against V3 there are 882 changed rankings. Both prior submission files retain their original SHA-256 digests.

## Reproduction

The team's V3 checkout and replay cache provide `dec_oof2.pkl`, `dec_test.pkl`, `dec_val.pkl` and `qq_test.pkl`. The original V3 environment supplies its training module path and configuration. Existing V2 feature caches and the official competition feature directory are also required. From the project root, with the published V3 environment active and `WILDLIFE_WORK` pointing to its cache, the following commands reproduce the selected components.

```sh
python v7_hyena_head.py oof --cache "$WILDLIFE_WORK" --output v7_hyena_head_oof.npz
python v7_hyena_head.py official --cache "$WILDLIFE_WORK" --output v7_hyena_head_official.npz
python v7_hyena_ensemble.py oof
python v7_hyena_ensemble.py official
python v7_hyena_leopard_transfer.py
python v7_mutual_consensus.py --cache "$WILDLIFE_WORK"
python v7_release.py --name submission_v7_catalog_consensus \
  --hyena-oof v7_hyena_tail_oof.npz --hyena-official v7_hyena_tail.csv \
  --leopard-oof v7_hyena_leopard_transfer_oof.npz --leopard-official v7_hyena_leopard_transfer.csv \
  --consensus-oof v7_mutual_consensus_oof.npz --consensus-official v7_mutual_consensus_test.csv \
  --cache "$WILDLIFE_WORK"
```

The complete paired results, per-rank changes and release digest are in `submission_v7_catalog_consensus_evaluation.json`. The earlier `graph_experiment.py` already implements the neighborhood overlap used in classical re-identification. The new component decision operates on disagreements among verified neighbors. [Zhong et al., CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Zhong_Re-Ranking_Person_Re-Identification_CVPR_2017_paper.html)
