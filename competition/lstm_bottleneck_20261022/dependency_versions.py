"""Read-only dependency/environment record; no GPU initialization."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import torch

root=Path(__file__).resolve().parent
result=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
    cuda_build=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
    package_versions={name:importlib.metadata.version(name) for name in ["numpy","pandas","torch"]},
    execution_settings=dict(cudnn_deterministic=True,cudnn_benchmark=False,
      matmul_tf32=False,cudnn_tf32=False,deterministic_algorithms=False,
      CUBLAS_WORKSPACE_CONFIG=os.environ.get("CUBLAS_WORKSPACE_CONFIG")),
    note="Settings above are applied by registered runtime; no claim of universal cross-device/retraining bitwise determinism.")
out=root/"runs/dependencies.json"
out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8",newline="\n")
print(result)
