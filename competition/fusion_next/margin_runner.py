"""Load this round's neural module before legacy projects alter Python's search path.

The frozen runner is kept byte-for-byte unchanged. The initial confirmation
attempt stopped at import, before any confirmation training or scoring.
"""
import importlib.util
import runpy
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('neural',root/'neural.py')
module=importlib.util.module_from_spec(spec);sys.modules['neural']=module;spec.loader.exec_module(module)
sys.path.insert(0,str(root))
runpy.run_path(str(root/'margin_finalize.py'),run_name='__main__')
