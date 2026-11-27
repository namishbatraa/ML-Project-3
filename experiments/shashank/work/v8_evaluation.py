"""Evaluate a contender against the actually submitted V7 ranks."""
import numpy as np
import pandas as pd

from v4_paired_evaluation import evaluate
from v5_model_evaluation import official_differences, overlay, ranking_matrix, reference_archives, top1_counts
from wildlife import DATA, ROOT


SUBMITTED = ROOT/'submission_v7_catalog_consensus.csv'
REFERENCE = ROOT/'submission_v7_catalog_consensus_oof.npz'


def v7_reference():
    ref = reference_archives()['tail']
    return dict(ref, predictions=overlay(ref,[REFERENCE]))


def paired(ref, proposed):
    r = evaluate(ref,proposed)
    top1_counts(r,ref,proposed)
    return r


def check_official(path):
    official_differences(path)
    current = pd.read_csv(path,dtype=str)
    before = pd.read_csv(SUBMITTED,dtype=str)
    test = pd.read_csv(DATA/'reid_student_data_main'/'test.csv',dtype=str)
    sample = pd.read_csv(DATA/'reid_student_data_main'/'sample_submission.csv',dtype=str)
    assert current.id.equals(test.id) and before.id.equals(test.id)
    assert current.columns.equals(sample.columns) and set(current.id)==set(sample.id)
    a,b = ranking_matrix(before.predictions),ranking_matrix(current.predictions)
    rows = {}
    for s,ix in test.groupby('species').indices.items():
        diff=a[ix]!=b[ix]
        rows[s]=dict(changed=int(diff.any(1).sum()),changes_by_rank=diff.sum(0).tolist())
    return dict(rows=len(current),changed=int(np.any(a!=b,1).sum()),first=int((a[:,0]!=b[:,0]).sum()),species=rows)
