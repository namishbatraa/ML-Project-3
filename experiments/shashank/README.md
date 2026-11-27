# Experimental submissions (Shashank Kumar)

`submissions/` holds every experimental file Shashank uploaded to Kaggle from 24 November onwards. His V2 uploads are in `V2/`. `SUBMISSIONS.md` in the repository root lists each upload with its date, public score and tag.

`work/` is the development code for the 24–25 November uploads, as it was run:
- the release scripts and every local module they import;
- the experiment logs (`v4_experiment_log.md`, `v7_experiment_log.md`, `v8_experiment_log.md`), which give the exact commands and the SHA-256 of the released files.

`v3_variants/` holds the 26–27 November uploads.
- They are built on V3's decision layer and run from `V3/`, like `experiments/namish/v3_variants/build_v32.py`.
- They need `WILDLIFE_DATA`, `WILDLIFE_WORK` and `SHASHANK_DIR` set as for V3 (see `run_v4.sh`).
- They were run with two local patches to V3 that do not change results:
  - `config.py`: the fork start method and one OpenCV thread per worker;
  - `sift.py`: the scale check computes the 2×2 determinant directly.

The scripts read intermediate caches from the development workspace, so they document what was run rather than form a standalone pipeline. The reproducible pipelines are `V1/`, `V2/` and `V3/`.

| Upload | Public | What changed | Code |
|---|---|---|---|
| v3_hyena_transport | 0.86313 | V3 v13 with hyena rankings taken from cohort mass transport (65 hyena rows, 6 first answers) | `work/cohort_mass_transport.py` writes `submission_cohort_mass_transport.csv`. The merge onto v13 was a one-off command that was not saved; it is recorded in `work/v3_hyena_transport_comparison.json`. |
| v4_leopard_tail | 0.86313 | leopard ranks 2–5 re-ordered by a frozen tail policy (627 leopard lists); first answers and `new_individual` slots kept | `python work/v4_decision_trials.py tail --write-csv submission_v4_leopard_tail.csv` (`work/v4_experiment_log.md`) |
| v7_catalog_consensus | 0.86335 | hyena tail ensemble, hyena-to-leopard transfer and mutual-consensus decisions | `work/v7_release.py` after the v7 stages (commands in `work/v7_experiment_log.md`) |
| v8_flank_geometry | 0.86349 | latent-flank known-animal ranking with a capture-geometry fallback, ranks 2–5 only | `work/v8_release.py` after the v8 stages (commands in `work/v8_experiment_log.md`) |
| v10_case_specialists | 0.86349 | case-specialist re-ranking on top of v8 | `work/v10_specialists.py` |
| v16_leopard_novelty | 0.86349 | first-choice release for leopards on top of v10 (2 rows) | `work/v16_first_choice_release.py` |
| v4_testmix | 0.86321 | V3 v30 with leopard models trained on test-mix query weights, identity prior 0.25 and expected-AP ordering; hyenas are v30 plus 13 rows from the v13 → v8 line | `v3_variants/build_w.py` (`PRIOR=0.25 NEW_FIRST=1`), then `v3_variants/build_final.py` |
| v5_linked_pooling | 0.86321 | v30's P(new) and P(animal) pooled over strongly linked test photos (≥15 SIFT inliers or MiewID cosine ≥0.5), plus test-mix rescues with a 0.1 margin | `v3_variants/build_pool.py` (validation: `exp_pool2.py`, `exp_margin.py`) |
| v5c_plus_shashank_line | 0.86327 | the official v30 file with only v5's decision changes, plus 14 decision rows from the v13 → v16 line | `v3_variants/make_v5b.py`, then `v3_variants/make_v5c.py` |
