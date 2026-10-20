"""Lock reviewed protocol and sources only after CPU correctness checks pass."""
import platform
import time
import numpy as np
import torch
import runner as r
import evaluate as e


def main():
    assert not (r.ROOT / "protocol.json").exists(), "Already registered; no overwrite"
    check = r.read(r.ROOT / "runs/cpu_checks.json")
    assert check["passed"] and check["training_updates"] == 0
    assert all(r.sha(r.ROOT / name) == h for name, h in check["sources"].items())
    draft = r.read(r.ROOT / "protocol_draft.json")
    # Final reviewed design is in a separate revision; the first draft is retained.
    revision = r.ROOT / "protocol_reviewed.json"
    if revision.exists():
        draft = r.read(revision)
    draft["status"] = "REGISTERED_BEFORE_ANY_NEW_TRAINING_OR_DEV_SCORING"
    draft["registered_unix"] = time.time()
    draft["data_fingerprint"] = r.acc.Data().fingerprint
    r.write(r.ROOT / "protocol.json", draft)
    r.write(r.ROOT / "runs/registration.json",
            dict(protocol_sha256=r.sha(r.ROOT / "protocol.json"), sources=r.source_hashes(),
                 data=draft["data_fingerprint"], reference_dev_hashes=e.reference_hashes(),
                 CPU_checks_sha256=r.sha(r.ROOT / "runs/cpu_checks.json"),
                 draft_sha256=r.sha(r.ROOT / "protocol_draft.json"),
                 historical_inventory_sha256=r.sha(r.ROOT / "research/prior_inventory.json"),
                 protocol_reviewed_sha256=r.sha(revision) if revision.exists() else None,
                 GPU_started=False, DEV_scores_read=False, CONF_read=False))
    r.write(r.ROOT / "runs/local_environment.json", dict(python=platform.python_version(),
            numpy=np.__version__, torch=torch.__version__, platform=platform.platform()))
    print("REGISTERED", r.sha(r.ROOT / "protocol.json"), r.sha(r.ROOT / "runs/registration.json"))


if __name__ == "__main__":
    main()
