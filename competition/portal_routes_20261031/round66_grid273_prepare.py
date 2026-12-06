"""Round 66: Grid 273 Sunday Holdout / Development Split & Prefix Isolation Protocol."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, write, sha

OUT = ROOT.parent / 'round66_grid273_sunday_protocol_20261104'
ORIGINS_WK = (576, 865, 1440)
ORIGINS_FWD = (336, 625, 861, 1150, 1439, 1728)
OUTER_FWD = (861, 1150, 1439)
H = 289
CELLS = 273


def prepare_sunday_holdout(table):
    ts = pd.to_datetime(table.iloc[:, 0])
    week = table.loc[ts.dt.dayofweek < 5].copy().reset_index(drop=True)
    sunday = table.loc[ts.dt.dayofweek == 6].copy().reset_index(drop=True)
    assert len(week) == 1438 and len(sunday) == 288 and table.shape == (1728, 274)

    # Bridge the last two Friday clock slots (23:50, 23:55) using weekday-only same-clock mean (never Sunday).
    wt = pd.to_datetime(week.iloc[:, 0])
    minute = wt.dt.hour * 60 + wt.dt.minute
    bridge = []
    for clock in (1430, 1435):
        observed = week.loc[minute == clock].iloc[:, 1:].to_numpy(dtype=float)
        assert len(observed) == 4
        bridge.append([str(wt.iloc[-1].normalize() + pd.Timedelta(minutes=clock)), *observed.mean(0)])
    inputs = pd.concat([week, pd.DataFrame(bridge, columns=week.columns)], ignore_index=True)
    assert inputs.shape == (1440, 274)
    return week, sunday, inputs


def main():
    assert not (OUT / 'plan.json').exists(), 'Protocol already registered.'
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(ROOT / 'data/grid273/grid_train.csv')
    week, sunday, inputs = prepare_sunday_holdout(table)

    week.to_csv(OUT / 'weekday_train.csv', index=False)
    sunday.to_csv(OUT / 'sunday_development_LOCAL_ONLY.csv', index=False)
    inputs.to_csv(OUT / 'weekday_inference_input.csv', index=False)

    # Verify Sunday mutation invariance:
    mutated = table.copy()
    mask = pd.to_datetime(table.iloc[:, 0]).dt.dayofweek == 6
    mutated.loc[mask, table.columns[1:]] = 1e12
    w2, _, i2 = prepare_sunday_holdout(mutated)
    pd.testing.assert_frame_equal(week, w2)
    pd.testing.assert_frame_equal(inputs, i2)

    # Also write physically truncated forward prefix files (336, 625, 861, 1150, 1439, 1728):
    fwd_rows = []
    for o in ORIGINS_FWD:
        p_path = OUT / f'prefix_{o}.csv'
        table.iloc[:o].to_csv(p_path, index=False)
        m_tab = table.copy()
        if o < len(table):
            m_tab.iloc[o:, 1:] = 1e12
        pd.testing.assert_frame_equal(table.iloc[:o], m_tab.iloc[:o])
        fwd_rows.append(dict(
            origin=o,
            sha256=sha(p_path),
            last_observed=str(table.iloc[o - 1, 0]),
        ))

    write(OUT / 'plan.json', dict(
        study='R66 Grid 273 Sunday development holdout & strict forward prefix protocol',
        cells=CELLS,
        thresholds=[10000, 100000],
        horizon=H,
        sunday_holdout=dict(
            weekday_train_rows=1438,
            weekday_train_sha256=sha(OUT / 'weekday_train.csv'),
            weekday_inference_rows=1440,
            weekday_inference_sha256=sha(OUT / 'weekday_inference_input.csv'),
            sunday_rows=288,
            sunday_sha256=sha(OUT / 'sunday_development_LOCAL_ONLY.csv'),
            sunday_uploaded_to_server=False,
            weekday_origins=list(ORIGINS_WK),
            scoring='first 288 forecast slots from origin 1440 align by clock to Sunday 00:00..23:55; slot 289 dropped',
        ),
        forward_prefixes=fwd_rows,
        forward_outer=list(OUTER_FWD),
        targets=dict(
            mean_relative_error_reduction_pct=1.5,
            mae_reduction_pct=3.0,
            rmse_reduction_pct=3.0,
            other_metrics_non_degrading=True,
        ),
        foundations=['chronos', 'timesfm', 'timestral', 't0gamma', 'toto1b', 'toto22m', 't0beta'],
        automatic_submission=False,
    ))
    print('REGISTERED_GRID273_PROTOCOL', OUT, flush=True)


if __name__ == '__main__':
    main()
