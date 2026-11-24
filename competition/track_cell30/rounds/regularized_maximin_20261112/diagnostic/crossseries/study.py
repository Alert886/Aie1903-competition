"""Child recipe activation belongs to frozen Trial23, not failed Trial15."""
from pathlib import Path
import importlib.util,sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
spec=importlib.util.spec_from_file_location("child_activation23",root/"study.py")
active=importlib.util.module_from_spec(spec);spec.loader.exec_module(active)
def identity():return active.identity()
def fit_reports(lock):return active.fit_reports(lock)
