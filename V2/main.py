"""Run the reproducible, feature-only competition pipeline."""
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['all','prepare','match','validate','submit','engineered','pose','listwise','linked','novelty','identity','hard_examples','anchors','multi'],default='all')
    args=parser.parse_args();root=Path(__file__).resolve().parent
    stages={
        'prepare':[['wildlife.py'],['experiment.py'],['graph_experiment.py']],
        'match':[['sift_match.py']],
        'validate':[['combine.py'],['simple_combine.py'],['finalize.py'],['finalize.py','--audit']],
        'submit':[['finalize.py','--submit']],
        'engineered':[
            ['engineered_reid.py'],
            ['engineered_reid.py','--gallery-evidence'],
            ['appearance_stress.py'],
            ['appearance_training.py'],
            ['select_appearance_submission.py'],
        ],
        'pose':[
            ['sift_inverted.py','--species','leopard'],
            ['distinct_sift.py'],
            ['distinct_sift.py','--test'],
            ['pose_rank_pipeline.py'],
            ['select_pose_sift.py'],
        ],
        'listwise':[['distinct_sift.py','--original-hard'],['run_listwise.py']],
        'linked':[['sighting_consensus.py']],
        'novelty':[['uncertain_novelty.py']],
        'identity':[['known_identity_head.py']],
        'hard_examples':[
            ['hard_example_training.py','--species','hyena'],
            ['hard_example_training.py','--species','leopard'],
            ['hard_example_audit.py'],
            ['hard_example_training.py','--finalize'],
        ],
        'anchors':[['anchor_gallery.py'],['confirm_anchor_gallery.py']],
        'multi':[['multi_retrieval.py']],
    }
    for stage in (['prepare','match','validate','submit'] if args.stage=='all' else [args.stage]):
        for command in stages[stage]:
            subprocess.run([sys.executable,*command],cwd=root,check=True)

if __name__=='__main__':main()
