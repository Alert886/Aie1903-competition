"""Pack visible weekday prefixes only; diagnostic input requires a frozen fit."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"boosted_residual_20261111"))
import fixed_legacy

core = fixed_legacy.core
WEEKDAY = core.ROOT/"round41_cell30_sunday_holdout_20261103/weekday_train.csv"
WEEKDAY_SHA = "6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae"


def prepare(origin):
    assert origin in core.ORIGINS
    if origin == 1439:
        lock = core.read(HERE/"selection.json")
        assert lock["fit_success"] and lock["min_pooled_fit_gain_fraction"] >= .001-1e-10
        assert lock["diagonal_control"]["fit_success"]
        assert lock["min_pooled_fit_gain_fraction"]-lock["diagonal_control"]["min_pooled_fit_gain_fraction"] >= .0001-1e-10
        import study
        assert lock["identity"] == study.identity()
    path = HERE/"inputs"/f"{origin}.npz"
    if path.exists():
        raise FileExistsError(path)
    assert core.sha(WEEKDAY) == WEEKDAY_SHA
    weekday = origin-290
    prefix = pd.read_csv(WEEKDAY, index_col=0, nrows=weekday)
    dates = pd.to_datetime(prefix.index)
    assert len(prefix) == weekday and prefix.shape[1] == 30
    assert not (dates.dayofweek >= 5).any() and np.all(np.diff(dates.asi8) == 300*10**9)
    future = pd.date_range(dates[-1]+pd.Timedelta(minutes=5), periods=289, freq="5min")
    history = prefix.to_numpy(float)
    assert np.isfinite(history).all() and (history >= 0).all()
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, history=history, timestamps=dates.asi8, future_timestamps=future.asi8,
                        columns=np.array(prefix.columns, dtype=str))
    core.write(path.with_suffix(".json"), {"origin_original": origin, "origin_weekday": weekday,
        "context_rows": weekday, "context_first_weekday_row": 0, "max_label_weekday": weekday-1,
        "first_context_timestamp": str(dates[0]), "last_context_timestamp": str(dates[-1]),
        "first_future_timestamp": str(future[0]), "last_future_timestamp": str(future[-1]),
        "future_truth_present": False, "sunday_used": False, "input_sha256": core.sha(path),
        "source_sha256": core.sha(Path(__file__)), "weekday_sha256": core.sha(WEEKDAY),
        "plan_sha256": core.sha(HERE/"PLAN.json"), "observed_zeros": int((history == 0).sum())})
    print(origin, history.shape, str(future[0]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins", type=int, nargs="+", default=[861, 1150])
    for origin in parser.parse_args().origins:
        prepare(origin)
