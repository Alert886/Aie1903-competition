"""Freeze a prefix-only, forward evaluation before generating any new forecasts."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT, write, sha

OUT=ROOT.parent/'round48_cell30_causal_state_20261104'
ORIGINS=(336,625,861,1150,1439)
OUTER=(861,1150,1439)
H=289


def mature(origin):
    result=[]
    for s in ORIGINS:
        if s+H<=origin and (not result or s>=result[-1]+H): result.append(s)
    return result


def main():
    assert not (OUT/'plan.json').exists(), 'Protocol already frozen.'
    table=pd.read_csv(ROOT/'data/cell30/cell_30_train.csv')
    assert table.shape==(1728,31)
    outrows=[];OUT.mkdir(exist_ok=True)
    for o in ORIGINS:
        path=OUT/f'prefix_{o}.csv';table.iloc[:o].to_csv(path,index=False)
        changed=table.copy();changed.iloc[o:,1:]=0
        pd.testing.assert_frame_equal(table.iloc[:o],changed.iloc[:o])
        outrows.append(dict(origin=o,sha256=sha(path),last_observed=str(table.iloc[o-1,0]),
            forecast_start=str(table.iloc[o,0]),forecast_end=str(table.iloc[o+H-1,0]),mature_origins=mature(o)))
    write(OUT/'plan.json',dict(
        study='R48 causal state correction',origins=outrows,outer=list(OUTER),horizon=H,
        reference='R45_style_causal_rebuild; same R30/R36 weekday recipe, fresh prefix experts; NOT the original submitted weights',
        reference_limitation='All complete forward outer windows are weekdays; R44/R45 weekend branches are inactive. This does not establish Saturday generalization.',
        foundations=['chronos','timesfm','timestral','t0gamma'],transforms=['raw','log'],
        expert_pool=['chronos_raw_median','chronos_log_median','timesfm_raw_median','timesfm_log_median',
            'timestral_raw_median','timestral_raw_integral','t0gamma_raw_median','t0gamma_raw_integral',
            't0gamma_log_median','lstm_simple','lstm_legacy_multiscale','clock_mean'],
        neural_seeds=[42,1903],simple_steps=2000,legacy_steps=600,
        legacy_cold_start='If no complete 144-input/289-label window exists, use simple LSTM as declared placeholder expert.',
        primary='state_experts',ablations=['experts_only','state_only'],
        state_features=['same-clock median deviation','same-clock robust spread','same-clock burst frequency',
            'recent momentum with 6h exponential decay','previous-day burst frequency','network momentum with decay',
            'same-clock history count confidence','prediction horizon'],
        correction='shared 14/6/11 coefficients; fixed 0.15 tanh relative cap, ridge0.03; five cell groups excluded; fit only mature disjoint forecast blocks',
        objective='equal five training metric ratios; smooth absolute error epsilon1; no hyperparameter search, no winner switching based on outer scores',
        causal_checks='only prefix CSV read by each model; complete labels end before origin; no backward fill, centered future rolling or target-flow routing; mutation tests',
        target_mean_ratio=.99,min_improved_metrics=4,min_four_metric_winning_blocks=2,max_single_metric_ratio=1.02,
        all_history_previously_exposed=True,chronological_validation=True,weekend_validation_available=False,
        official_scores_used_for_fit=False,automatic_submission=False))
    print('FROZEN',OUT)
    print(outrows)


if __name__=='__main__':main()
