"""S11: higher-capacity LightGBM for the unified stage-1 (and stage-2), otherwise identical to S10."""
import warnings; warnings.filterwarnings('ignore')
import sys
sys.path.append('/home/claude/work')
import evalver, exp_unified, s8
CAP=dict(evalver.PC,num_leaves=63,min_data_in_leaf=100,learning_rate=0.04)
for m in (evalver,exp_unified,s8): m.PC=CAP; m.NR=800
sys.argv=['pipeline_s8.py','s11','extra88']
exec(open('pipeline_s8.py').read())
