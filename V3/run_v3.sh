#!/bin/sh
# V3: reproduce submission_v13.csv, submission_v30.csv and submission_v34.csv. Requires the V2 pipeline outputs (forecast caches + its 0.858 submission).
set -e
export WILDLIFE_DATA=${WILDLIFE_DATA:-data} WILDLIFE_WORK=${WILDLIFE_WORK:-work_cache} SHASHANK_DIR=${SHASHANK_DIR:-../V2}
python pack.py                     # 1. pack the provided per-image SIFT arrays
python make_pca_trainonly.py       # 2. PCA-whitened global descriptors (fitted on train only)
python mkval_s.py                  # 3. candidate features on the 10 V2 test-like validation splits
python mktest6.py                  # 4. candidate features for the test set
python make_links.py               # 5. SIFT-verified links between query photos
python decision_data.py val        # 6. decision dataset (fills SIFT for V2-only candidates)
python decision_data.py test
python exp_decision.py             # 7. leak-free validation of the decision layer
python exp_decision2.py            #    ... with verified-chain features (prints per-split results)
python build_v13.py                # 8. writes submission_v13.csv (format-checked)
python exp_v30.py                  # 9. leak-free validation of the v30 changes (prints per-split results)
python build_v30.py                # 10. writes submission_v30.csv (format-checked)
# v34: LNBNN evidence (needs faiss-cpu; uses the outputs of steps 1-6 above)
python lnbnn_build.py              # 11. LNBNN neighbour lists of every photo's SIFT descriptors (LNBNN_NPROBE, default 16 as used for v34)
python v34_data.py val             # 12. LNBNN features, LNBNN candidate rows, background-checked SIFT
python v34_data.py test
python exp_v34.py                  # 13. leak-free validation vs v30; writes the per-species rule to v34_choice.json
python build_v34.py                # 14. writes submission_v34.csv (format-checked)
# v34p: viewpoint coverage + linked-photo pooling on top of v34
python exp_v34p.py                 # 15. leak-free validation of v34p against v30 and v34 (per split, two seed sets)
VP=1 POOL=1 python build_v34p.py submission_v34.csv submission_v34p_viewpoint_pooling.csv   # 16. writes submission_v34p_viewpoint_pooling.csv (format-checked)
