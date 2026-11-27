# Wildlife re-identification experiment log

## Baseline and selection protocol

The frozen submission is `submission_v3_hyena_confidence.csv`. The team reported public MAP@5 of 0.86313 for this file, 0.86279 for the preceding V3 file, and 0.85819 for the joint-specialists V2 file. No private test labels or scores are available. The public scores are historical context only.

The local baseline replays V3's leopard decisions from identity-held-out predictions and the shipped hyena transport settings. Production used three LightGBM seeds. The archived out-of-fold leopard predictions use one. All five changes are evaluated separately against this baseline. Each species contributes its fraction of the 2,791 official test queries. The uncertainty calculation resamples the underlying animal within species and keeps all appearances of each animal together.

The two designated stress checks are seed 73991 for both species, then 8881 for leopards and 69761 for hyenas. They were previously used to develop V2/V3, so they provide stress tests with paired comparisons. The five planned interventions have one fixed decision policy each. For promotion require a positive change on each stress check and a positive lower bound on the pooled 99% identity-bootstrap interval (five comparisons). A public score requires an actual Kaggle evaluation. Reusing episodes, training sets and historical design decisions limits the interpretation of these intervals.

## Audit before experimentation

- The workspace contains 188 top-level Python files, 236 JSON files, 60 submission CSVs, and zero notebooks at initial inspection. Previous runs already covered scratch MLPs, listwise losses, generic propagation and pseudo-label EM, PLDA-like models, SIFT retrieval, match verification, and novelty thresholds.
- The file named `v3_ranking_scope_audit.json` measures earlier V2 predictions. The replayed V3 decision cache covers 8,041 leopard appearances from 4,364 photos and 3,271 hyena appearances from 1,661 photos. Counting repeated appearances as independently sampled animals would give misleading uncertainty.
- On the V3 leopard replay, 6,777 of 8,041 appearances were correct at rank one. Of the rest, 558 shortlisted known animals lost to novelty, 242 correct animals were absent from the candidate table, 272 novel animals lost to a known identity, and 192 shortlisted known animals lost to another known identity. These groups account for 41.2%, 26.5%, 15.4%, and 17.0% of lost reciprocal-rank credit, respectively. Correct retrieval alone cannot guarantee a higher submission score.
- The earlier V2 split audit found that known leopards without their query viewpoint in the gallery contributed roughly 40% of lost leopard credit on two historical checks. This motivates measuring candidate recovery and realized MAP separately.
- Hyenas make up 26.7% of training images and 43.6% of test images. The nearest raw-descriptor leopard gallery photo shares the query's coarse viewpoint 58.6% of the time on the 73991 simulation and 76.3% on official test. The nearest known photo also changes as gallery size changes.
- Global features are finite, the feature-index IDs are unique, and train and test IDs are disjoint. The supplied local features include 35 test images with zero keypoints. Evaluation uses feature-based retrieval and trained classical models. Test labels are unavailable.
- V3's PCA used the descriptors of all official training images. Simulated validation query descriptors therefore contributed to that unsupervised transform. Supervised V3 decision-layer folds group by underlying animal identity. The same validation episodes have influenced earlier model selection.
- The V3 gallery reconstruction matches all five historical leopard galleries. On hyena seed 90131 it reintroduces 25 deliberately withheld opposite-side photos. This matters for interpreting the joint V3 training features. The shipped hyena rankings use the V2-based transport model, and all five new policies target leopards only.
- The V3 replay is 0.875884 locally with equal episode weights within species. Historical checks are 0.863657 and 0.898486. All 8,041 leopard validation orders match the original single-seed decision code. The reconstructed hyena policy reproduces all 1,217 official hyena rankings. The frozen official CSV SHA-256 is `4b55dab49744840958c7e1c92048c25bb5e8fccbf718d7f4f97fd956a9994032`.

## Ranked experiments

| Priority | Hypothesis | Main failure targeted | Cost |
| --- | --- | --- | --- |
| 1 | Gallery-only, viewpoint-aware recovery with a separate retrieval rule can rescue known animals that V3 fails to return. | Missing known identity | Medium |
| 2 | Directly estimating whether the leading known animal beats novelty can correct open-set decisions. | Known ranked behind novelty | Low |
| 3 | Non-conflicting evidence from geometrically linked sightings can resolve a disputed identity. | Weak direct match or incorrect propagation | Medium |
| 4 | A direct comparison of the two leading known candidates can resolve global-versus-local disagreement. | Incorrect ranking among known animals | Low |
| 5 | Optimizing the ordering of all five reported labels can recover credit V3's limited set of moves leaves available. | Lower-rank loss | Low |

### Fixed decision policies

For experiment 2, a three-outcome gradient-boosted classifier estimates the probability of a particular known candidate, novelty, and any other known animal. It swaps the top two if V3 places novelty first and the named candidate beats novelty by more than 0.20 probability. Experiment 4 trains a pair classifier on queries whose correct animal is one of the pair. It swaps the first two known animals if the second wins with probability above 0.76. Both learn from three historical development catalogs. For every validation query, fits exclude its animal fold and its catalog. Repeated training photos have equal total weight within each fit. Their inputs include gallery-fit retrieval scores, rank agreement, local geometry and V2 rank. No animal ID enters either classifier as a feature.

For experiment 3, direct evidence from a neighbor requires at least 12 verified query-to-query inliers, global similarity of at least 0.10, and a single agreed animal with both a top-three copula rank and at least 12 gallery inliers on the voting neighbor. The receiving sighting must independently support that candidate. Conflicting verified witnesses veto the change. Experiment 5 considers the unrestricted posterior ranking and requires more than 0.05 increase in predicted reciprocal rank over the frozen baseline order.

An extra retrieval-only challenge uses seed 20261124, fixed before scoring. The comparator has five gallery-fitted retrieval channels. It gets the same additional shortlist budget as the new retriever. The design includes known animals with a withheld viewpoint and identities absent from the gallery. This measures shortlist recovery on a fresh catalog drawn from previously studied training animals. End-to-end scores still come from the full historical V3 replay.

## End-to-end results

| Fixed policy | Test-mix validation MAP@5 | Delta from V3 | 73991 delta | Secondary check delta | Appearances helped / hurt |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3 reference | 0.875884 | — | — | — | — |
| Cross-view fifth-place recovery | 0.875341 | −0.000543 | −0.001467 | −0.000236 | 0 / 40 |
| Known versus novel classifier | 0.875267 | −0.000617 | +0.000667 | −0.000197 | 32 / 49 |
| Verified sightings with agreement | 0.875646 | −0.000238 | +0.000583 | −0.000786 | 8 / 18 |
| Known-identity head-to-head classifier | 0.875792 | −0.000092 | +0.000111 | 0.000000 | 6 / 7 |
| Full posterior order | 0.875980 | +0.000096 | +0.000606 | +0.000020 | 28 / 19 |

The posterior ordering improved three of five leopard episodes and had a 99% paired delta interval of [−0.000374, +0.000687]. The head-to-head model can change lower ranks without changing reciprocal rank, which is why the helped/hurt counts can be smaller than the number of edited rows. The known-versus-novel policy gained 16 units of reciprocal-rank credit on known animals and lost 24.5 units on novel animals. Halving the simulated novelty odds would change its pooled delta to +0.000250, while doubling them gives −0.001802.

On V3's known leopards, same-view coverage in the catalog separates MAP@5 of 0.9166 (5,369 appearances) from 0.5281 without that coverage (691 appearances). Catalog size also matters. A known animal with one gallery photo scores 0.4329 (203 appearances), two or three photos score 0.5323 (376), and four or more score 0.9119 (5,481). These overlapping factors explain why broad interventions can improve difficult sightings and lower the overall score.

## Follow-ups

1. The cross-view classifier trained on all positives but only high-similarity negative pairs, then scored the entire catalog. The original fifth-rank intervention rescued zero of the 242 missing V3 identities with two additional proposals. On the new retrieval challenge the baseline found six extra known leopards with two extra candidates and the cross-view retriever found zero. The corrected replication trains on the full eligible distribution with the same gate, architecture and shortlist budget.
2. The full posterior model gave its best results on one of the harder catalogs. Genuine novelty still lost credit. To test its ability to rank known animals independently, lock rank one and the position or absence of novelty. Reorder remaining known animals only when the expected gain exceeds 0.05 of the largest available reciprocal rank, under the probability distribution conditioned on the remaining known animals. This gate is fixed before scoring.
3. The novelty intervention changes sign when the assumed prevalence changes. Estimate the target catalog's novelty prevalence from its unlabeled query features before reconsidering adjacent known/novel choices. Fit the estimator on other development catalogs with disjoint query-animal folds. Record prevalence estimates alongside realized errors after evaluation.

| Follow-up | Test-mix validation MAP@5 | Delta | 73991 delta | Secondary delta | Helped / hurt |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cross-view recovery with full negatives, leopard | 0.875799 | −0.000085 | −0.000267 | −0.000078 | 3 / 9 |
| Conditional known-identity ordering, leopard | 0.876799 | +0.000915 | +0.001939 | +0.000714 | 116 / 73 |
| Unlabeled novelty-prevalence estimate, leopard | 0.875974 | +0.000090 | +0.000833 | 0.000000 | 26 / 24 |
| Same full-negative cross-view rule transferred to hyenas | 0.876031 | +0.000147 | 0.000000 | +0.000135 | 6 / 1 |
| Cross-view evidence added to the known-versus-novel classifier | 0.875681 | −0.000203 | −0.000333 | −0.000197 | 1 / 7 |

The conditional ordering improved four of five leopard catalogs. Its pooled 95% paired interval was [−0.000289, +0.002030]. Changing simulated novelty odds from half to double leaves the pooled gain positive throughout, since all 1,981 truly novel leopard appearances retain exactly the same reciprocal rank. The prevalence estimator overestimated the share of new animals by 15.4 percentage points on one development catalog before shrinkage. A weak gallery can look like a high proportion of previously unseen animals.

The repaired cross-view signal replicated on two seeded retrieval-only catalogs. Compared with giving the five-channel reference the same two extra candidates, it recovered five more known leopards on seed 20261124 and nine more on the subsequently opened 20261125. On the second catalog known-only MAP@5 rose from 0.73458 to 0.73826 for leopards and from 0.63477 to 0.64357 for hyenas. These gains are against a gallery-fit retrieval reference. The fixed rank-five policy against the full V3 pipeline still lost ground for leopards, while the hyena transfer's full-stack 99% interval was [−0.000034, +0.000377]. This motivated a final ablation of whether the new signal adds information to a classifier deciding between a named known animal and novelty.

That ablation used two otherwise identical three-outcome classifiers, with separate animal folds for fitting and temperature calibration. The new classifier added view-conditioned logits, ranks, margin to the strongest rival and catalog viewpoint coverage. Ten top choices changed, with one improvement, seven regressions and two ties. The fresh retrieval results show a reproducible signal at candidate-generation time. The two full-stack integration experiments show how little new evidence it contributed beyond V3 for the final ranking.

## Reproducing the comparisons

Generate `dec_oof2.pkl`, the query-link tables and the official feature tables using the team's V3 checkout and its V2 forecast caches. V3's `run_v3.sh` documents these inputs. Set `WILDLIFE_WORK` to that cache directory, `WILDLIFE_DATA_DIR` to the competition-data root, and run these commands from the workspace with the project's NumPy, pandas, SciPy and scikit-learn environment.

```sh
python v4_paired_evaluation.py
python v4_crossview_recovery.py
python v4_score_trial.py v4_crossview_predictions.npz
for policy in novelty linked duel posterior tail
do
    python v4_decision_trials.py "$policy"
    python v4_score_trial.py "v4_${policy}_predictions.npz"
done
python v4_crossview_recovery.py --full-negatives
python v4_score_trial.py v4_crossview_full_predictions.npz
python v4_crossview_recovery.py --full-negatives --species hyena
python v4_prevalence_shift.py --oof "$WILDLIFE_WORK/dec_oof2.pkl"
python v4_score_trial.py v4_prevalence_predictions.npz
python v4_crossview_decision.py --features-only
python v4_crossview_decision.py
```

The results JSON next to each prediction archive includes animal-level paired intervals, per-episode results, historical stress checks, and changes in reciprocal rank by error type. The reference archive records the allowed gallery identities per episode. The evaluator checks candidate identities and query alignment before scoring. The historical public score for each new trial is pending until a participant chooses to submit it.

For the official conditional-order candidate, put the team's V3 source on `PYTHONPATH`, set `WILDLIFE_DATA`, `WILDLIFE_WORK` and `SHASHANK_DIR` as in V3, and run the following command with a new output filename.

```sh
python v4_decision_trials.py tail --write-csv submission_v4_leopard_tail.csv
```

The saved file has SHA-256 `12eb764bbe9a4ed651f74e268060335da6f0e4c4981a2b4e94c8ba224098700a`. All 2,791 IDs match the test order, with five unique species-valid labels per row. Exactly 627 leopard rankings differ from the submitted V3 file. The numbers of changes at ranks one through five are 0, 153, 512, 543 and 546. Every row retains its original first choice and novelty placement, and all hyena rows match V3. Rebuilding V3's original three-seed decision from local official features matched 1,563 of the team's 1,574 shipped leopard lists. The candidate locks the first choice and novelty position from the actual submitted V3 file. The source of the 11 differences remains unverified.

## Production-model check and decision

Refitting the published three production model seeds on each of the original five identity folds changed 81 baseline rankings relative to the earlier single-seed replay. The same frozen tail policy improved four of five leopard catalogs. The test-species-weighted validation score moved from 0.876547 to 0.877272, with 110 appearances gaining credit and 76 losing credit. The 95% animal-bootstrap interval for the difference was [−0.000482, +0.001786] and the 99% interval was [−0.001072, +0.002047]. The historical stress checks moved from 0.864829 to 0.866262 and from 0.899102 to 0.899796. This uses the same animals as the single-seed replay. See `v4_tail_production_check.json` for per-episode scores.

```sh
python v4_tail_production_check.py --cache "$WILDLIFE_WORK" --output v4_tail_production_check_replay.json
```

Of ten full-pipeline comparisons, the conditional tail is the strongest experimental CSV in this series. Its positive point estimate survived the production-seed check. The paired intervals include zero, so V3 retains its status as the strongest public-scored submission. The new CSV has no Kaggle score yet. No Kaggle slot was used in this work.
