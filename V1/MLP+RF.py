"""Run the final previous MLP + RF submission generator in this bundle."""
from pathlib import Path
import runpy
import sys

project = Path(__file__).resolve().parent / 'ml_proj'
sys.path.insert(0, str(project))
runpy.run_path(str(project / 'MLP+RF.py'), run_name='__main__')
