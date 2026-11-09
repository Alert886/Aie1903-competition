"""Build the complete Grid273 TimeGPT pilot archive from the completed run."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np

from run_pilot import MODEL, ORIGIN, REFERENCE, WORK, prepare, sha


def main():
    result = json.loads((WORK / "pilot_results.json").read_text(encoding="utf-8"))
    plan, request, aliases, future, truth, v5, v12 = prepare()
    if result["plan"] != plan or set(result["scores"]) != {"v5", "v12", "zero_shot", "finetuned"}:
        raise ValueError("The saved Grid273 pilot is incomplete or refers to different inputs")
    stage = WORK / "archive_stage"
    pilot = stage / WORK.name
    pilot.mkdir(parents=True, exist_ok=True)
    copied = []

    def copy(source, relative):
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        copied.append(target)

    for name in ("run_pilot.py", "pilot_plan.json", "pilot_results.json", "status.json",
                 f"{MODEL}_zero_shot.npy", f"{MODEL}_finetuned.npy"):
        copy(WORK / name, Path(WORK.name) / name)
    for relative in (
        "verify_grid_budget.py",
        "dependencies/gridroot/input/data/grid_train.csv",
        f"dependencies/gridroot/v5_reference_windows_20261107/prediction_{ORIGIN}.npy",
        f"r8_budget_aligned/members_{ORIGIN}.npy",
        "r8_v5_budget_fusion/selection.json",
        f"r8_v5_budget_fusion/overall_one_prediction_{ORIGIN}.npy",
    ):
        copy(REFERENCE / relative, Path(REFERENCE.name) / relative)
    copy(WORK / "replay_grid_timegpt.py", Path("replay_grid_timegpt.py"))
    copy(WORK / "GRID273_TIMEGPT_REPORT.md", Path("README.md"))

    history = pilot / "request_history.csv"
    request.to_csv(history, index=False)
    copied.append(history)
    arrays = dict(truth=truth, v5=v5, v12=v12, timestamps=future.to_numpy(),
                  series=np.array(plan["series"]), aliases=np.array(aliases))
    weight = 0.5 * np.clip(np.log10(np.maximum(v12, 1.0)) - 4.0, 0.0, 1.0)
    for arm in ("zero_shot", "finetuned"):
        prediction = np.load(WORK / f"{MODEL}_{arm}.npy", allow_pickle=False)
        arrays[arm] = prediction
        arrays[f"blend_{arm}"] = (1 - weight) * v12 + weight * prediction
    panel = pilot / "evaluation_panel.npz"
    np.savez_compressed(panel, **arrays)
    copied.append(panel)
    requirements = stage / "requirements.txt"
    requirements.write_text("nixtla==0.9.0\nnumpy==2.5.4\npandas==2.3.3\n", encoding="utf-8")
    copied.append(requirements)

    manifest = stage / "manifest.json"
    records = [dict(path=p.relative_to(stage).as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p in copied]
    manifest.write_text(json.dumps(dict(files=records), indent=2) + "\n", encoding="utf-8", newline="\n")
    subprocess.run([sys.executable, str(stage / "replay_grid_timegpt.py")], check=True)
    archive = WORK / "grid273_timegpt_pilot_20261109.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in copied + [manifest]:
            bundle.write(path, path.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        for row in records:
            import hashlib
            assert hashlib.sha256(bundle.read(row["path"])).hexdigest() == row["sha256"]
    print(json.dumps(dict(files=len(records), archive_bytes=archive.stat().st_size, sha256=sha(archive))))


if __name__ == "__main__":
    main()
