"""Only registered DEV CUDA work; release marker precedes separate CPU selection."""
import json
import os
import platform
import subprocess
import sys
import torch
import runner as r

r.guard(cuda=True)
r.acc.runtime(42)
r.write(r.ROOT / "runs/remote_environment.json", dict(
    python=platform.python_version(), torch=torch.__version__, CUDA=torch.version.cuda,
    cudnn=torch.backends.cudnn.version(), cuda_available=torch.cuda.is_available(),
    device=torch.cuda.get_device_name(0), cudnn_deterministic=torch.backends.cudnn.deterministic,
    cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_tf32=torch.backends.cudnn.allow_tf32,
    matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
    CUBLAS_WORKSPACE_CONFIG=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    pid=os.getpid(), protocol_sha256=r.sha(r.ROOT / "protocol.json")))
r.screen()
r.cuda_audit()
r.write(r.ROOT / "runs/gpu_complete.json", dict(passed=True, GPU_released=True, PID=os.getpid(),
          audit_sha256=r.sha(r.ROOT / "runs/audit_cuda.json"), budget=r.read(r.ROOT / "runs/budget.json")))
print("ALL_CUDA_WORK_FINISHED", flush=True)
