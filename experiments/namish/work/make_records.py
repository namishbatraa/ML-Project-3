"""Writes SUBMISSIONS.md, CONTRIBUTIONS.md, experiments/README.md and tag_submissions.sh from one table
(the Kaggle submissions page, read 2026-11-26)."""
from pathlib import Path
R = Path('/home/claude/ml-project-3')
V2C, V1C, V30C = '6e153a7', '806576f', 'd4aa6f7'
NS, EX, PEND = 'Namish Batra', 'EXP', 'PENDING'
# (date IST, member, Kaggle file, public, repo location, generating code, tag, tag target)
S = [
 ('2026-11-19 12:33', 'Shashank Kumar', 'submission.csv', '0.82538', 'V2/submission.csv', 'V2 pipeline (V2/main.py stages)', 'shashank-submission-2026-11-19', V2C),
 ('2026-11-19 13:00', 'Shashank Kumar', 'submission_best.csv', '0.82110', 'V2/submission_best.csv', 'V2 pipeline', 'shashank-best-2026-11-19', V2C),
 ('2026-11-19 14:18', 'Shashank Kumar', 'submission_listwise.csv', '0.84043', 'V2/submission_listwise.csv', 'V2 pipeline', 'shashank-listwise-2026-11-19', V2C),
 ('2026-11-20 11:06', NS, 'submission_v2.csv', '0.81729', 'experiments/namish/submissions/', 'early pipeline in experiments/namish/work (exact command not recorded)', 'namish-v2-2026-11-20', EX),
 ('2026-11-20 12:15', 'Shashank Kumar', 'submission_uncertain_novelty.csv', '0.84221', 'V2/submission_uncertain_novelty.csv', 'V2 pipeline', 'shashank-uncertain_novelty-2026-11-20', V2C),
 ('2026-11-20 22:34', 'Shashank Kumar', 'submission_confirmed_anchors.csv', '0.84751', 'V2/submission_confirmed_anchors.csv', 'V2 pipeline', 'shashank-confirmed_anchors-2026-11-20', V2C),
 ('2026-11-21 08:41', 'Shashank Kumar', 'submission_multi_retrieval.csv', '0.84985', 'V2/submission_multi_retrieval.csv', 'V2 pipeline', 'shashank-multi_retrieval-2026-11-21', V2C),
 ('2026-11-21 12:44', 'Shashank Kumar', 'submission_joint_specialists_leopard.csv', '0.85819', 'V2/submission_joint_specialists_leopard.csv', '**V2 final**: V2/best.py', 'v2-2026-11-21', V2C),
 ('2026-11-21 13:09', 'Shashank Kumar', 'submission_view_anchor_adaptation.csv', '0.85712', 'V2/submission_view_anchor_adaptation.csv', 'V2 pipeline', 'shashank-view_anchor_adaptation-2026-11-21', V2C),
 ('2026-11-22 13:06', NS, 'submission_v5.csv', '0.83787', 'experiments/namish/submissions/', 'early pipeline in experiments/namish/work (exact command not recorded)', 'namish-v5-2026-11-22', EX),
 ('2026-11-22 14:22', 'Tarandeep Singh Wadhwa', 'submission_mlprf_v2.csv', '0.80558', 'V1/ml_proj/generalization_outputs/previous_mlp_rf_submission/submission_mlp+rf_v2.csv', '**V1 final**: V1/MLP+RF.py', 'v1-2026-11-22', V1C),
 ('2026-11-22 15:07', 'Shashank Kumar', 'submission_audited_novelty.csv', '0.85758', 'V2/submission_audited_novelty.csv', 'V2 pipeline', 'shashank-audited_novelty-2026-11-22', V2C),
 ('2026-11-23 11:25', NS, 'submission_v11.csv', '0.83839', 'experiments/namish/submissions/', 'early pipeline in experiments/namish/work (exact command not recorded)', 'namish-v11-2026-11-23', EX),
 ('2026-11-23 13:08', NS, 'submission_v12.csv', '0.85839', 'experiments/namish/submissions/', 'work/build_v12.py: override rule on V2', 'namish-v12-2026-11-23', EX),
 ('2026-11-23 14:23', NS, 'submission_v13.csv', '0.86279', 'V3/submission_v13.csv', '**V3 (first)**: V3/build_v13.py', 'v3-2026-11-23', None),
 ('2026-11-23 18:05', NS, 'submission_v14.csv', '0.86248', 'experiments/namish/submissions/', 'work/build_v14.py: v13 layer also for hyenas', 'namish-v14-2026-11-23', EX),
 ('2026-11-24 00:16', NS, 'submission_v16.csv', '0.86168', 'experiments/namish/submissions/', 'work/build_v16.py: extra side features', 'namish-v16-2026-11-24', EX),
 ('2026-11-24 12:29', 'Shashank Kumar', 'submission_v3_hyena_transport.csv', '0.86313', 'not in repository', 'not in repository', 'shashank-v3_hyena_transport-2026-11-24', PEND),
 ('2026-11-24 21:46', 'Shashank Kumar', 'submission_v4_leopard_tail.csv', '0.86313', 'not in repository', 'not in repository', 'shashank-v4_leopard_tail-2026-11-24', PEND),
 ('2026-11-24 22:01', NS, 'submission_v17.csv', '0.85421', 'experiments/namish/submissions/', 'work/build_v17.py: evidence pooled across test photos', 'namish-v17-2026-11-24', EX),
 ('2026-11-24 22:32', 'Shashank Kumar', 'submission_v7_catalog_consensus.csv', '0.86335', 'not in repository', 'not in repository', 'shashank-v7_catalog_consensus-2026-11-24', PEND),
 ('2026-11-24 22:56', 'Shashank Kumar', 'submission_v8_flank_geometry.csv', '0.86349', 'not in repository', 'not in repository', 'shashank-v8_flank_geometry-2026-11-24', PEND),
 ('2026-11-25 13:12', NS, 'submission_v24s.csv', '0.85074', 'experiments/namish/submissions/', 'scratch model: scratch/build_s10test.py + build_s10test_seeds.py, two runs averaged (averaging step not saved)', 'namish-v24s-2026-11-25', EX),
 ('2026-11-25 13:33', 'Shashank Kumar', 'submission_v10_case_specialists.csv', '0.86349', 'not in repository', 'not in repository', 'shashank-v10_case_specialists-2026-11-25', PEND),
 ('2026-11-25 13:56', 'Shashank Kumar', 'submission_v16_leopard_novelty.csv', '0.86349', 'not in repository', 'not in repository', 'shashank-v16_leopard_novelty-2026-11-25', PEND),
 ('2026-11-25 17:09', NS, 'submission_v27.csv', '0.85665', 'experiments/namish/submissions/', 'scratch/build_v27.py: hyena re-order + cluster vote', 'namish-v27-2026-11-25', EX),
 ('2026-11-25 18:04', NS, 'submission_v28.csv', '0.86253', 'experiments/namish/submissions/', 'work/build_v28.py: layer without new-first moves', 'namish-v28-2026-11-25', EX),
 ('2026-11-26 11:26', NS, 'submission_v30.csv', '0.86376', 'V3/submission_v30.csv', '**V3 (final)**: V3/build_v30.py', 'v30-2026-11-26', V30C),
 ('2026-11-26 14:38', NS, 'submission_v32.csv', '0.86277', 'experiments/namish/submissions/', 'v3_variants/build_v32.py: leopards without base-retrieval features', 'namish-v32-2026-11-26', EX),
 ('2026-11-26 14:39', NS, 'submission_v31.csv', '0.85831', 'experiments/namish/submissions/', 'work/build_v30.py (writes v30 and v31): hyena known/new decisions', 'namish-v31-2026-11-26', EX),
]
assert len(S) == 30

rows = []
for i, (d, m, f, sc, where, code, tag, tgt) in enumerate(S, 1):
    w = 'not in repository' if where == 'not in repository' else (f'`{where}{f}`' if where.endswith('/') else f'`{where}`')
    t = f'`{tag}`' + (' (pending: code not pushed)' if tgt is PEND else '')
    rows.append(f'| {i} | {d} | {m} | `{f}` | {sc} | {w} | {code} | {t} |')
(R / 'SUBMISSIONS.md').write_text(f"""# Kaggle submissions

All 30 uploads of team Nashta, from the Kaggle submissions page (times in IST). Each is tagged in this repository
with its version and submission date (`sh tag_submissions.sh` creates the tags). The final submission is
**v30** (`V3/submission_v30.csv`, public MAP@5 0.86376).

| # | Submitted | Member | Kaggle file | Public | File in repository | Code | Tag |
|---|---|---|---|---|---|---|---|
""" + '\n'.join(rows) + """

Six of Shashank's uploads from 24-25 Nov are not in the repository yet; their tags are created once their code is
pushed. The `experiments/` folder holds Namish's experimental uploads and the development code that produced them
(see `experiments/README.md`).
""")

(R / 'CONTRIBUTIONS.md').write_text("""# Individual contributions

| Member | Kaggle account | Contribution |
|---|---|---|
| Tarandeep Singh Wadhwa | Tarandeep24587 | **V1**: MLP + random forest pipeline (`V1/`), the 33 vs 53 feature study, joint known/new MLP and the gradient boosting comparison |
| Shashank Kumar | Shashank kumar | **V2**: portfolio of feature-only specialists and the test-like validation splits (`V2/`); later V3 experiments on hyena and leopard ordering (best public 0.86349) |
| Namish Batra | namishbatraa | **V3**: decision layer on V2 (v13, v30), SIFT verification and verified chains, LightGBM decision models, ablations and error analysis (`V3/`, `experiments/namish/`); report notebook and repository documentation |

Commit history: `git log --format='%an %ad %s' --date=short`. Every Kaggle upload and who made it: `SUBMISSIONS.md`.
""")

(R / 'experiments' / 'README.md').write_text("""# Experimental submissions (Namish Batra)

`submissions/` holds every experimental file Namish uploaded to Kaggle that is not one of the three model versions
(V3's v13 and v30 are in `V3/`). `SUBMISSIONS.md` in the repository root lists each upload with its date, public score,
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
""")

lines = ['#!/bin/sh', '# Creates one annotated tag per Kaggle submission (project rule 1c) and pushes them.',
         '# Run from the repository root after the submissions-record branch is merged.', 'set -e',
         'git fetch origin --tags', 'EXP=$(git log -1 --format=%H origin/main -- experiments/README.md)',
         '[ -n "$EXP" ] || { echo "merge the submissions-record branch first"; exit 1; }', 'NEWTAGS=""',
         't() { if git rev-parse -q --verify "refs/tags/$1" >/dev/null; then echo "exists: $1"; else git tag -a "$1" "$2" -m "$3"; NEWTAGS="$NEWTAGS $1"; echo "tagged: $1"; fi; }']
pending = []
for d, m, f, sc, where, code, tag, tgt in S:
    msg = f'Kaggle submission {d} IST, {f}, public MAP@5 {sc} ({m})'
    if tgt is PEND: pending.append(tag); continue
    if tgt is None: continue  # v3-2026-11-23 already exists
    lines.append(f't {tag} {"$EXP" if tgt == EX else tgt} "{msg}"')
lines += ['[ -z "$NEWTAGS" ] || git push origin $NEWTAGS',
          'echo "pending until their code is pushed: ' + ' '.join(pending) + '"']
p = R / 'tag_submissions.sh'; p.write_text('\n'.join(lines) + '\n'); p.chmod(0o755)
print('written')
