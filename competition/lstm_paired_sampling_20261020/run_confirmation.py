"""Orchestration only: execute already-frozen training and CUDA checks."""
import os
import platform
import sampling as s
import torch

token = s.read(s.ROOT/"runs/confirmation_authorization.json")
assert s.sha(s.PROJECT/token["global_frozen_path"]) == token["global_frozen_sha256"]
s.require_authorization()
s.orig.acc.runtime(42)
s.write(s.ROOT/"runs/remote_environment.json", dict(
    python=platform.python_version(), torch=torch.__version__, CUDA=torch.version.cuda,
    cudnn=torch.backends.cudnn.version(), device=torch.cuda.get_device_name(0),
    cudnn_deterministic=torch.backends.cudnn.deterministic,
    cudnn_benchmark=torch.backends.cudnn.benchmark,
    cudnn_tf32=torch.backends.cudnn.allow_tf32,
    matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
    CUBLAS_WORKSPACE_CONFIG=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    pid=os.getpid(), authorization_sha256=s.sha(s.ROOT/"runs/confirmation_authorization.json"),
    launcher_sha256=s.sha(__file__)))
s.screen_future()
s.audit_cuda()
