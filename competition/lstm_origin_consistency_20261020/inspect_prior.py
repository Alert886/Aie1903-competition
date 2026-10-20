"""Read-only, allowlisted history inventory; never stat/open unknown .!!! entries."""
from pathlib import Path
import hashlib
import json
import os
import re
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SKIP = {"runs", ".git", ".venv", "venv", "__pycache__", "output", "replay_inputs",
        "research", "records", "source_snapshots", "prebinding_snapshots", "revisions"}
TERMS = {
    "cross_origin": r"rolling.origin|forecast.instabil|revision.consisten|origin.consisten|相邻.{0,15}起点|跨起点|预测修订",
    "spectral_augmentation": r"FrAug|frequency.{0,15}augment|spectral.{0,15}augment|频域.{0,8}增强",
    "related_only": r"FreDF|mixup|SAM|SWA|orthogonal|masked|stability|consisten",
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def walk(folder):
    with os.scandir(folder) as entries:
        for e in sorted(entries, key=lambda e: e.name):
            # This check precedes is_dir/is_file/stat/open.
            if e.name.startswith(".!!!") or e.name.startswith(".") or e.name in SKIP:
                continue
            if e.is_dir(follow_symlinks=False):
                yield from walk(Path(e.path))
            elif e.is_file(follow_symlinks=False) and Path(e.name).suffix in {".py", ".md", ".json"}:
                if e.name in {"delivery_manifest.json", "environment.json"}:
                    continue
                yield Path(e.path)


def main():
    folders = []
    with os.scandir(ROOT) as entries:
        for e in entries:
            if e.name.startswith(".!!!") or e.name == HERE.name:
                continue
            if (e.name.startswith("lstm_") or e.name in {
                    "volatility_decision_20261019", "volatility_gate_20261019",
                    "volatility_subsets_20261019", "damping_20261019", "level_memory_20261019"}):
                if e.is_dir(follow_symlinks=False):
                    folders.append(Path(e.path))
    records = []
    for folder in sorted(folders):
        for p in walk(folder):
            raw = p.read_bytes()
            txt = raw.decode("utf-8-sig", errors="replace")
            matches = {}
            for key, pat in TERMS.items():
                lines = [{"line": i, "text": line[:300]} for i, line in enumerate(txt.splitlines(), 1)
                         if re.search(pat, line, flags=re.I)]
                if lines:
                    matches[key] = lines[:12]
            records.append({"path": p.relative_to(ROOT).as_posix(),
                            "sha256": hashlib.sha256(raw).hexdigest(), "matches": matches})
    out = HERE / "research"
    out.mkdir(parents=True, exist_ok=True)
    report = {"scope": "Allowlisted pure experiment source/protocol/readme only; no runs arrays, weights or new CONF",
              "excluded_unknown_entries_before_stat": True,
              "folders": [p.name for p in sorted(folders)], "files": records,
              "cross_origin_hits": [r["path"] for r in records if "cross_origin" in r["matches"]],
              "spectral_augmentation_hits": [r["path"] for r in records if "spectral_augmentation" in r["matches"]]}
    (out / "prior_inventory.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"folders": len(folders), "files": len(records),
                      "cross_origin_hits": report["cross_origin_hits"],
                      "spectral_augmentation_hits": report["spectral_augmentation_hits"]}, ensure_ascii=False))
    # Primary-source code only; saved for inspection, not executed/imported.
    urls = {
        "Learner.py": "https://raw.githubusercontent.com/daan-caljon/Dynamic-N-BEATS-S/main/src/methods/Learner.py",
        "metrics.py": "https://raw.githubusercontent.com/daan-caljon/Dynamic-N-BEATS-S/main/src/methods/utils/metrics.py",
        "README.md": "https://raw.githubusercontent.com/daan-caljon/Dynamic-N-BEATS-S/main/README.md",
    }
    sources = []
    for name, url in urls.items():
        dest = out / ("official_" + name + ".txt")
        req = urllib.request.Request(url, headers={"User-Agent": "AIE1903-research"})
        with urllib.request.urlopen(req, timeout=30) as response:
            content = response.read()
        dest.write_bytes(content)
        sources.append({"url": url, "saved_as": dest.name,
                        "sha256": hashlib.sha256(content).hexdigest(),
                        "purpose": "Read-only official implementation inspection; no execution/data/weights"})
    (out / "official_code_sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    print("Official source snapshots saved; no model run.")


if __name__ == "__main__":
    main()
