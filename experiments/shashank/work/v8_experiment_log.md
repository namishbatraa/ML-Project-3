# V8 experiments against the submitted wildlife model

The team reported **0.86335 public MAP@5** for V7, an improvement of 0.00022 over the previously reported 0.86313. All scores in the experiment table are local held-out MAP@5. Official prediction differences were computed without test labels.

The one experimental upload from this round is `submission_v8_flank_geometry.csv`. It scored **0.878702** against V7's **0.878560**. V7 remains the public-scored choice. The experiments do not support a large leaderboard gain.

## Where the points were lost

Across 11,312 historical query appearances, V7 called 1,110 known sightings new. On 475, the correct name was already second. There were also 363 sightings where the first choice was a known animal and the correct `new_individual` label was second. Only 47 sightings had two different named animals in the first two slots with the second one correct. This made the open-set decision the main target.

The production inputs matched the labels and feature rows by ID. An independent replay found exact agreement for the V2 probabilities carried into the V3 candidate table. Gallery size changed considerably. Historical leopard galleries contained 266–293 animals and 2,935–3,174 photos. The official gallery contained 345 animals and 5,251 photos. The median separation of the new code network’s two leading leopard candidates fell from 0.353 on the historical catalogs to 0.158 on official queries.

## Experiments

| Intervention | Pooled MAP@5 | First choices gained / lost |
| --- | ---: | ---: |
| Submitted V7 | 0.878560 | Reference |
| Dense code-prediction network and boosted correction model | 0.875227 | 78 / 149 |
| Bayesian gallery model with separate animal and flank effects, used for first-choice novelty | 0.878137 | 32 / 49 |
| Model trained on the raw amplitude and shape of each descriptor | 0.878560 | 3 / 3 |
| Three-photograph SIFT track consistency | 0.878159 | 3 / 12 |
| Novelty density among unrelated, high-confidence sightings | 0.878350 | 62 / 60 |
| Four-expert learned mixture, aggressive first-choice rule | 0.877250 | 59 / 92 |
| Domain-weighted committee of footprint, stability, code and flank signals | 0.877514 | 40 / 64 |
| Require two independently implemented signal families to nominate the same first choice | 0.878505 | 18 / 21 |
| Equalize gallery difficulty using 48 distractor animals per repeated draw | 0.877460 | 45 / 60 |
| Use the flank model to rank known identities | 0.878608 | 0 / 0 |

The fully connected code network learned 192 binary attributes per catalog animal from the supplied global features. Half expressed similarity to gallery-derived animal pairs and half formed a random error-correcting code. A matched direct classifier had the same architecture and saw the same within-animal feature interpolation. On a separate, newly sampled catalog, giving four shortlist slots to the direct model and one to the code network increased known-hyena top-five recall from 64.55% to 67.82%. The corresponding full-V7 fifth-slot replacement reduced pooled validation MAP@5 by 0.000249.

The Bayesian flank model improved known-only retrieval on a separate new catalog. Hyena MAP@5 rose from 0.5540 to 0.6690 relative to the same model with one shared representation per animal. Leopard MAP@5 rose from 0.6907 to 0.7217. Discriminating a known animal from an uncataloged lookalike remained harder. For the four-expert mixture, fitting a different blend for each query lowered known-animal log loss from 0.60966 to 0.59820. The aggressive mixture still lost 92 previously correct first choices.

## Evaluation and scope

The pooled metric uses official species proportions and equal weight for each historical catalog within a species. Confidence intervals resample whole animals within species. The ten catalogs have been reused for earlier development, so the intervals do not capture experiment selection. One historical hyena gallery had a reconstruction discrepancy. The validation pipeline preserves V7's ranking for that catalog where the affected candidate evidence would be required. The fresh catalogs test retrieval on new partitions of supplied training data; they do not supply end-to-end leaderboard scores.

The official outputs are produced by the numerical models using supplied global and SIFT features. The experiments use NumPy, SciPy, pandas, scikit-learn and the existing permitted LightGBM posterior outputs. Code and result files use the `v8_` prefix. Each evaluated release stores a full keyed validation ranking, an aligned official CSV and an evaluation JSON with its content digest, rank changes and bootstrap intervals.

## Candidate assembled from the viewpoint and novelty models

`submission_v8_viewpoint_candidate.csv` combines the conditional known-animal flank model with the named-to-novel correction from the catalog-stability experiment. A first-choice swap requires the combined ranking to retain the exact two original contenders. This combination was examined after the individual experiments. It is an exploratory candidate.

| Held-out comparison | Submitted V7 | Viewpoint candidate |
| --- | ---: | ---: |
| Pooled MAP@5 | 0.878560 | 0.878622 |
| Hard catalog | 0.867584 | 0.868137 |
| Secondary catalog | 0.900806 | 0.901022 |
| Weighted toward observed test difficulty | 0.883970 | 0.883844 |

The pooled change was +0.000062, with an animal-bootstrap 95% interval of −0.000392 to +0.000483. Of the 28 changed validation first choices, 10 became correct, 12 ceased to be correct, and six were wrong in both models. Lower ranks contributed to the small positive pooled change.

The 2,791-row file has 463 changed rankings relative to V7. Six changes affect first place. Test IDs, row order, five distinct labels per row and species were checked against the competition files. SHA-256 is `266e0b74746f43414c5353ea90aaf2bc565a102d5dbee8e4eadd6ddfa82409c1`. Neither public nor private V8 scores are available. The existing V7 CSV has its original digest.

To assemble that candidate from the saved model outputs, point `WILDLIFE_WORK` at the V3 replay cache and run from the project root.

```sh
python v8_release.py --name submission_v8_viewpoint_candidate \
  --oof v8_latent_flank_known_oof.npz --test v8_latent_flank_known_official.npz \
  --adjust-oof v8_critic_mirror_oof.npz --adjust-test v8_critic_mirror_test.npz \
  --cache "$WILDLIFE_WORK"
```

## Final experimental file

A final pair classifier added absolute pixel coordinates and crop extent to the previously normalized SIFT keypoint clouds. In a new catalog its known-only retrieval effect was negative for hyenas and inconclusive for leopards. Applied only to pairs of named V7 candidates, it raised pooled MAP@5 by 0.000025 with both stress checks positive. The final candidate uses the flank model first and uses the crop classifier on rows where the flank model retains the V7 list. This combination was selected on reused historical catalogs.

| Held-out comparison | Submitted V7 | Flank and geometry |
| --- | ---: | ---: |
| Pooled MAP@5 | 0.878560 | 0.878702 |
| Hard catalog | 0.867584 | 0.868015 |
| Secondary catalog | 0.900806 | 0.901162 |
| Weighted toward observed test difficulty | 0.883970 | 0.884005 |

The paired 95% interval for the pooled change was **−0.000075 to +0.000374**. It gained reciprocal-rank credit on 27 historical appearances and lost credit on 20. The official CSV changes 152 hyena lists and 379 leopard lists, all at ranks two through five. The version that additionally switched six official first choices had a slightly higher pooled estimate but declined on the test-difficulty-weighted check and lost more correct historical first choices than it gained.

The 2,791 IDs, their order, unique predictions and species validity were verified again after writing the final file. Its SHA-256 is `6f13c6d187afaf3c135722ed298d0f297b8b98b3574f0dbeb9b7c0694819b628`. V8 has not been uploaded to Kaggle.

```sh
python v8_release.py --name submission_v8_flank_geometry \
  --oof v8_latent_flank_known_oof.npz --test v8_latent_flank_known_official.npz \
  --fallback-oof v8_capture_named_oof.npz --fallback-test v8_capture_named_test.csv \
  --cache "$WILDLIFE_WORK"
```
