import warnings; warnings.filterwarnings('ignore')
import sys; sys.path.append('/home/claude/work')
src=open('pipeline_s8.py').read().replace("load('s4', 'cal')","load('s12', 'cal')").replace("load('s4', 'c88')","load('s12', 'c88')").replace("load('s4', 'anc')","load('s12', 'anc')")
sys.argv=['pipeline_s8.py','s12','extra88']; exec(src)
