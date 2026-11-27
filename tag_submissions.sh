#!/bin/sh
# Creates one annotated tag per Kaggle submission (project rule 1c) and pushes them.
# Run from the repository root after the submissions-record branch is merged.
set -e
git fetch origin --tags
EXP=$(git log -1 --format=%H origin/main -- experiments/README.md)
[ -n "$EXP" ] || { echo "merge the submissions-record branch first"; exit 1; }
NEWTAGS=""
t() { if git rev-parse -q --verify "refs/tags/$1" >/dev/null; then echo "exists: $1"; else git tag -a "$1" "$2" -m "$3"; NEWTAGS="$NEWTAGS $1"; echo "tagged: $1"; fi; }
t shashank-submission-2026-11-19 6e153a7 "Kaggle submission 2026-11-19 12:33 IST, submission.csv, public MAP@5 0.82538 (Shashank Kumar)"
t shashank-best-2026-11-19 6e153a7 "Kaggle submission 2026-11-19 13:00 IST, submission_best.csv, public MAP@5 0.82110 (Shashank Kumar)"
t shashank-listwise-2026-11-19 6e153a7 "Kaggle submission 2026-11-19 14:18 IST, submission_listwise.csv, public MAP@5 0.84043 (Shashank Kumar)"
t namish-v2-2026-11-20 $EXP "Kaggle submission 2026-11-20 11:06 IST, submission_v2.csv, public MAP@5 0.81729 (Namish Batra)"
t shashank-uncertain_novelty-2026-11-20 6e153a7 "Kaggle submission 2026-11-20 12:15 IST, submission_uncertain_novelty.csv, public MAP@5 0.84221 (Shashank Kumar)"
t shashank-confirmed_anchors-2026-11-20 6e153a7 "Kaggle submission 2026-11-20 22:34 IST, submission_confirmed_anchors.csv, public MAP@5 0.84751 (Shashank Kumar)"
t shashank-multi_retrieval-2026-11-21 6e153a7 "Kaggle submission 2026-11-21 08:41 IST, submission_multi_retrieval.csv, public MAP@5 0.84985 (Shashank Kumar)"
t v2-2026-11-21 6e153a7 "Kaggle submission 2026-11-21 12:44 IST, submission_joint_specialists_leopard.csv, public MAP@5 0.85819 (Shashank Kumar)"
t shashank-view_anchor_adaptation-2026-11-21 6e153a7 "Kaggle submission 2026-11-21 13:09 IST, submission_view_anchor_adaptation.csv, public MAP@5 0.85712 (Shashank Kumar)"
t namish-v5-2026-11-22 $EXP "Kaggle submission 2026-11-22 13:06 IST, submission_v5.csv, public MAP@5 0.83787 (Namish Batra)"
t v1-2026-11-22 806576f "Kaggle submission 2026-11-22 14:22 IST, submission_mlprf_v2.csv, public MAP@5 0.80558 (Tarandeep Singh Wadhwa)"
t shashank-audited_novelty-2026-11-22 6e153a7 "Kaggle submission 2026-11-22 15:07 IST, submission_audited_novelty.csv, public MAP@5 0.85758 (Shashank Kumar)"
t namish-v11-2026-11-23 $EXP "Kaggle submission 2026-11-23 11:25 IST, submission_v11.csv, public MAP@5 0.83839 (Namish Batra)"
t namish-v12-2026-11-23 $EXP "Kaggle submission 2026-11-23 13:08 IST, submission_v12.csv, public MAP@5 0.85839 (Namish Batra)"
t namish-v14-2026-11-23 $EXP "Kaggle submission 2026-11-23 18:05 IST, submission_v14.csv, public MAP@5 0.86248 (Namish Batra)"
t namish-v16-2026-11-24 $EXP "Kaggle submission 2026-11-24 00:16 IST, submission_v16.csv, public MAP@5 0.86168 (Namish Batra)"
t namish-v17-2026-11-24 $EXP "Kaggle submission 2026-11-24 22:01 IST, submission_v17.csv, public MAP@5 0.85421 (Namish Batra)"
t namish-v24s-2026-11-25 $EXP "Kaggle submission 2026-11-25 13:12 IST, submission_v24s.csv, public MAP@5 0.85074 (Namish Batra)"
t namish-v27-2026-11-25 $EXP "Kaggle submission 2026-11-25 17:09 IST, submission_v27.csv, public MAP@5 0.85665 (Namish Batra)"
t namish-v28-2026-11-25 $EXP "Kaggle submission 2026-11-25 18:04 IST, submission_v28.csv, public MAP@5 0.86253 (Namish Batra)"
t v30-2026-11-26 d4aa6f7 "Kaggle submission 2026-11-26 11:26 IST, submission_v30.csv, public MAP@5 0.86376 (Namish Batra)"
t namish-v32-2026-11-26 $EXP "Kaggle submission 2026-11-26 14:38 IST, submission_v32.csv, public MAP@5 0.86277 (Namish Batra)"
t namish-v31-2026-11-26 $EXP "Kaggle submission 2026-11-26 14:39 IST, submission_v31.csv, public MAP@5 0.85831 (Namish Batra)"
SH=$(git log -1 --format=%H origin/main -- experiments/shashank/README.md)
t shashank-v3_hyena_transport-2026-11-24 $SH "Kaggle submission 2026-11-24 12:29 IST, submission_v3_hyena_transport.csv, public MAP@5 0.86313 (Shashank Kumar)"
t shashank-v4_leopard_tail-2026-11-24 $SH "Kaggle submission 2026-11-24 21:46 IST, submission_v4_leopard_tail.csv, public MAP@5 0.86313 (Shashank Kumar)"
t shashank-v7_catalog_consensus-2026-11-24 $SH "Kaggle submission 2026-11-24 22:32 IST, submission_v7_catalog_consensus.csv, public MAP@5 0.86335 (Shashank Kumar)"
t shashank-v8_flank_geometry-2026-11-24 $SH "Kaggle submission 2026-11-24 22:56 IST, submission_v8_flank_geometry.csv, public MAP@5 0.86349 (Shashank Kumar)"
t shashank-v10_case_specialists-2026-11-25 $SH "Kaggle submission 2026-11-25 13:33 IST, submission_v10_case_specialists.csv, public MAP@5 0.86349 (Shashank Kumar)"
t shashank-v16_leopard_novelty-2026-11-25 $SH "Kaggle submission 2026-11-25 13:56 IST, submission_v16_leopard_novelty.csv, public MAP@5 0.86349 (Shashank Kumar)"
t shashank-v4_testmix-2026-11-26 $SH "Kaggle submission 2026-11-26, submission_v4_testmix.csv, public MAP@5 0.86321 (Shashank Kumar)"
t shashank-v5_linked_pooling-2026-11-27 $SH "Kaggle submission 2026-11-27, submission_v5_linked_pooling.csv, public MAP@5 0.86321 (Shashank Kumar)"
t shashank-v5c_plus_shashank_line-2026-11-27 $SH "Kaggle submission 2026-11-27, submission_v5c_plus_shashank_line.csv, public MAP@5 0.86327 (Shashank Kumar)"
V34=$(git log -1 --format=%H origin/main -- V3/submission_v34.csv)
t v34-2026-11-27 $V34 "Kaggle submission 2026-11-27, submission_v34.csv, public MAP@5 0.86902 (Namish Batra)"
V34P=$(git log -1 --format=%H origin/main -- V3/submission_v34p_viewpoint_pooling.csv)
t v34p-2026-11-27 $V34P "Kaggle submission 2026-11-27, submission_v34p_viewpoint_pooling.csv, public MAP@5 0.87449 (Shashank Kumar)"
[ -z "$NEWTAGS" ] || git push origin $NEWTAGS
