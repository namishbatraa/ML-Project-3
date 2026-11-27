#!/bin/sh
# V4 = V3 v30 + test-mix decision layer for leopards. Needs the V2 outputs (SHASHANK_DIR) and the V3 submissions.
set -e
export WILDLIFE_DATA=${WILDLIFE_DATA:-data} WILDLIFE_WORK=${WILDLIFE_WORK:-work_cache} SHASHANK_DIR=${SHASHANK_DIR:-..}
export WILDLIFE_OUT=${WILDLIFE_OUT:-./} V3_DIR=${V3_DIR:-../ML-Project-3/V3}
export REF_CSV=$V3_DIR/submission_v30.csv
PY=${PY:-python}
# 1-10: rebuild the V3 caches exactly as V3/run_v3.sh (about 75 minutes on 7 cores)
for s in pack make_pca_trainonly mkval_s mktest6 make_links; do $PY $s.py; done
$PY decision_data.py val; $PY decision_data.py test
$PY exp_decision.py; $PY exp_decision2.py
# 11: validation under the test identity mix (prints per-split MAP@5, unweighted and test-mix)
$PY exp_w.py; $PY exp_w2.py; $PY exp_w3.py
# 12: final models (3 seeds, test-mix weights, identity prior 0.25) and the submission
PRIOR=0.25 NEW_FIRST=1 $PY build_w.py submission_w_layer.csv
$PY build_final.py $V3_DIR/submission_v30.csv $V3_DIR/submission_v13.csv $SHASHANK_DIR/submission_v8_flank_geometry.csv submission_v4_testmix.csv
