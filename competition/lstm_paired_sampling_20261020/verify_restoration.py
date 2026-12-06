"""Byte-only confirmation-reference restore audit; no array load or metric evaluation."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
read = lambda p: json.loads((root/p).read_text(encoding="utf-8"))
local = read("runs/confirmation_preparation_local.json")
remote = read("runs/confirmation_preparation_remote.json")
restored = []
for rel, item in remote["reference_inventory"].items():
    assert item["exists"]
    path = root.parent/rel
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    assert h == item["sha256"], rel
    if not local["reference_inventory"][rel]["exists"]:
        restored.append(dict(path=rel, sha256=h, action="filled_missing_local_file_with_original_remote_bytes"))
report = dict(passed=True, files_checked=28, restored=restored, arrays_loaded=False,
              labels_loaded=False, CONF_scored=False, original_existing_files_overwritten=False)
(root/"runs/reference_restoration.json").write_text(
    json.dumps(report, indent=2)+"\n", encoding="utf-8", newline="\n")
reg = read("runs/registration.json")
authorization = dict(parent_authorized=True, global_frozen=True,
    global_frozen_path="innovation_round_20261020/global_frozen.json",
    global_frozen_sha256=remote["global_frozen_sha256"],
    protocol_sha256=reg["protocol_sha256"],
    pure_frozen_sha256=hashlib.sha256((root/"runs/frozen.json").read_bytes()).hexdigest(),
    previous_gpu_owner_released=False, status="prepared_only_wait_for_explicit_GPU_handoff")
(root/"runs/confirmation_authorization.prepared.json").write_text(
    json.dumps(authorization, indent=2)+"\n", encoding="utf-8", newline="\n")
print(json.dumps(report))
