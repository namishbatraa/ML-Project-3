# Experimental submissions (Namish Batra)

`submissions/` holds every experimental file Namish uploaded to Kaggle that is not one of the three model versions
(V3's v13, v30, v34 and v34p are in `V3/`). `SUBMISSIONS.md` in the repository root lists each upload with its date, public score,
generating script and tag.

`work/` and `scratch/` are the development code as it was run: `work/` is the V3 decision-layer line (validation
experiments `exp_*.py`, ablations, `build_v*.py` submission builders), `scratch/` the separate model built from scratch
(v18s-v27). `v3_variants/build_v32.py` was run from `V3/`. The scripts read intermediate files from the development
workspace (`/home/claude/data`), so they document what was run rather than form a standalone pipeline; the
reproducible pipelines are `V1/`, `V2/` and `V3/`.

| Upload | Public | What changed | Code |
|---|---|---|---|
| v2, v5, v11 | 0.81729, 0.83787, 0.83839 | early retrieval and reranking models | `work/` (exact command not recorded) |
| v12 | 0.85839 | override rule on V2's ranking | `work/build_v12.py` |
| v14 | 0.86248 | v13's decision layer also applied to hyenas | `work/build_v14.py` |
| v16 | 0.86168 | extra side features in the layer | `work/build_v16.py` |
| v17 | 0.85421 | evidence pooled across test photos of the same animal | `work/build_v17.py` |
| v24s | 0.85074 | scratch model, two runs of 3 seeds averaged | `scratch/build_s10test.py`, `scratch/build_s10test_seeds.py` |
| v27 | 0.85665 | hyena re-ordering plus a cluster vote | `scratch/build_v27.py` |
| v28 | 0.86253 | layer without "new_individual first" moves | `work/build_v28.py` |
| v31 | 0.85831 | v30 plus hyena known/new decisions | `work/build_v30.py` |
| v32 | 0.86277 | v30 with leopards from models without raw-similarity features | `v3_variants/build_v32.py` |
