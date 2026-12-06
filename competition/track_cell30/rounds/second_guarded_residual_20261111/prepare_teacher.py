"""Prepare new teachers with all protected Sunday blocks globally excluded."""

import importlib.util
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "weekend_transfer_20261111"
spec = importlib.util.spec_from_file_location("transfer_prepare", PREVIOUS / "prepare.py")
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
original_blocks = shared.blocks


def protected_blocks(values, dates, cutoff):
    day, visible = original_blocks(values, dates, cutoff)
    # Union of 04-08, 10-14, 16-24 plus cyclic +/-60min embargo.
    # Only Sunday 01:00-03:00 (24 five-minute points) remains visible.
    allowed = (np.arange(288) >= 12) & (np.arange(288) < 36)
    visible[0] &= allowed
    day[0, ~visible[0]] = 0.
    return day, visible


def main():
    shared.OUTPUT = HERE / "teacher_inputs"
    shared.OUTPUT.mkdir(exist_ok=False)
    shared.blocks = protected_blocks
    dates, _, values = shared.raw_data()
    # Concrete leakage test: protected labels must not change any day/visibility arrays.
    for domain, raw in values.items():
        for cutoff in (861, 1150, 1439, 1728):
            before = protected_blocks(raw, dates, cutoff)
            altered = raw.copy()
            rows = np.arange(len(raw))
            sunday_protected = (rows >= 2) & (rows < 290) & ~((rows >= 14) & (rows < 38))
            altered[sunday_protected] = 1e12
            altered[cutoff:] = 9e11
            after = protected_blocks(altered, dates, cutoff)
            for a, b in zip(before, after):
                np.testing.assert_array_equal(a, b)
    for origin in (861, 1150, 1439, 1728):
        shared.prepare_case(str(origin), origin)
        path = shared.OUTPUT / f"{origin}.json"
        metadata = shared.json.loads(path.read_text(encoding="utf-8"))
        metadata["global_protocol_wrapper_sha256"] = shared.sha(Path(__file__))
        metadata["all_protected_blocks_globally_excluded"] = True
        metadata["allowed_sunday_slots"] = [12, 36]
        metadata["sunday_dev_or_reserve_truth_exported"] = False
        metadata["protected_label_and_future_mutation_test"] = "passed"
        assert all(x["visible_sunday"] == 24 for x in metadata["domains"].values())
        path.write_text(shared.json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
