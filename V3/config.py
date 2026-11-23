"""Paths. Set WILDLIFE_DATA to the folder holding the competition data (reid_student_data_main contents:
train.csv, test.csv, miewid_features.npy, miewid_ids.csv, sample_submission.csv, plus the extracted
sift_features_train.npz/ and sift_features_test.npz/ folders), WILDLIFE_WORK to a writable folder for
intermediate files, and SHASHANK_DIR to the V2 pipeline folder (its forecast caches and 0.858 submission)."""
import os
DATA=os.path.join(os.environ.get('WILDLIFE_DATA','data'),'')
WORK=os.path.join(os.environ.get('WILDLIFE_WORK','work_cache'),'')
SH=os.environ.get('SHASHANK_DIR','../V2')
V2_SUBMISSION=os.environ.get('V2_SUBMISSION',os.path.join(SH,'submission_joint_specialists_leopard.csv'))
OUT=os.path.join(os.environ.get('WILDLIFE_OUT','.'),'')
os.makedirs(WORK,exist_ok=True)
