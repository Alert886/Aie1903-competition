"""Download pinned public Granite r2 files using the stream-and-hash helper."""
from pathlib import Path
import importlib.util
p=Path(__file__).resolve().parents[1]/'foundation_toto_20261018/download_public.py'
spec=importlib.util.spec_from_file_location('toto_download_helper',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.REPO='ibm-granite/granite-timeseries-patchtst-fm-r2'
m.REVISION='b125275f9204d37cbb81fe47b9cf5e08a521e829'
if __name__=='__main__':m.main()
