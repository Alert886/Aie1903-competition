"""Isolate variate attention using history-only group IDs; GPU is serialized."""
import os
import sys
import time
import gc
import inspect
import importlib.metadata as md
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sys.dont_write_bytecode = True
import numpy as np
import common as c


def main():
    spec = c.guard()
    global_path = c.P/"innovation_round_20261020/global_frozen.json"
    release = c.read(global_path)
    assert release["confirmation_authorized"]
    for name in ["protocol.json", "source_registration.json", "runs/frozen.json", "confirm_native.py"]:
        assert release["files"][(c.ROOT/name).relative_to(c.P).as_posix()] == c.sha(c.ROOT/name)
    assert c.read(c.ROOT / "cpu_checks.json")["passed"]
    cp = c.P / "foundation_toto_20261018/checkpoint"
    for name, digest in spec["checkpoint"]["files"].items():
        assert c.sha(cp / name) == digest
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from toto2 import Toto2Model
    assert md.version("toto-2") == "2.0.0"
    model_source = inspect.getfile(Toto2Model)
    assert c.sha(model_source) == spec["model_source_sha256"]
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    start = time.monotonic()
    model = Toto2Model.from_pretrained(cp, local_files_only=True, token=False).to("cuda").eval()
    c.write(c.ROOT / "environment_gpu_confirmation.json", dict(
        python=sys.version, executable=sys.executable,
        versions={name: md.version(name) for name in ["torch", "toto-2", "numpy", "scipy", "pandas"]},
        model_source_sha256=c.sha(model_source), gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda, load_seconds=time.monotonic()-start,
        parameters=sum(p.numel() for p in model.parameters())))

    def forward(x, labels):
        t = torch.as_tensor(x[None], device="cuda")
        ids = torch.as_tensor(labels[None], device="cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        begin = time.monotonic()
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            a = model.forecast(dict(target=t, target_mask=torch.ones_like(t, dtype=torch.bool),
                                   series_ids=ids), horizon=289, decode_block_size=None,
                               has_missing_values=False).float().cpu().numpy()[:, 0]
        torch.cuda.synchronize()
        assert a.shape == (9, 217, 289) and np.isfinite(a).all()
        return np.ascontiguousarray(a), dict(seconds=time.monotonic()-begin,
                                              peak_bytes=torch.cuda.max_memory_allocated())

    data = c.ev.Data()
    checks = []
    for o in c.CONF+[1728]:
        x = c.inputs(data.values, o)
        assignments = c.groups(data.values, o)
        c.write(c.ROOT / f"runs/groups/{o}.json", dict(origin=o, labels={k: v.tolist() for k, v in assignments.items()},
                input_sha256=__import__("hashlib").sha256(x.tobytes()).hexdigest(),
                source_registration_sha256=c.sha(c.ROOT / "source_registration.json")))
        for name in ["joint", *c.NATIVE_METHODS]:
            labels = assignments[name]
            native, stats = forward(x, labels)
            path = c.ROOT / f"runs/native/{name}/{o}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            assert not path.exists()
            np.save(path, native)
            c.write(path.with_suffix(".json"), dict(origin=o, method=name, sha256=c.sha(path), **stats,
                    source_registration_sha256=c.sha(c.ROOT / "source_registration.json")))
            if name in c.CHECK_METHODS and o == c.CONF[0]:
                poison = data.values.copy()
                poison[o:] = 1e15
                a, _ = forward(c.inputs(poison, o), c.groups(poison, o)[name])
                b, _ = forward(c.inputs(data.values[:o], o), c.groups(data.values[:o], o)[name])
                d, _ = forward(x, labels+100)
                np.testing.assert_array_equal(native, a)
                np.testing.assert_array_equal(native, b)
                np.testing.assert_array_equal(native, d)
                # The largest group is chosen by prefix-only counts, before scores.
                group = int(np.argmax(np.bincount(labels)))
                inside = labels == group
                intervention = x.copy()
                intervention[~inside] *= 1.75
                changed, _ = forward(intervention, labels)
                np.testing.assert_array_equal(native[:, inside], changed[:, inside])
                checks.append(dict(method=name, origin=o, future_poison=0., prefix=0.,
                                   label_renaming=0., other_group_intervention=0.))
            print("SUBSPACE_CONFIRM_NATIVE", o, name, stats, flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = Toto2Model.from_pretrained(cp, local_files_only=True, token=False).to("cuda").eval()
    for name in c.CHECK_METHODS:
        o = c.CONF[0]
        a, _ = forward(c.inputs(data.values, o), c.groups(data.values, o)[name])
        np.testing.assert_array_equal(a, np.load(c.ROOT / f"runs/native/{name}/{o}.npy", allow_pickle=False))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    c.write(c.ROOT / "runs/native_verification_confirmation.json", dict(passed=True, checks=checks, reload_max_abs=0.,
            CONF_read=False, global_frozen_sha256=c.sha(global_path), confirmation_native_source_sha256=c.sha(__file__), source_registration_sha256=c.sha(c.ROOT / "source_registration.json")))
    print("SUBSPACE_CONFIRM_GPU_RELEASED", flush=True)


if __name__ == "__main__":
    main()
