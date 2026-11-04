from round33_protocol import ROOT,write
OUT=ROOT.parent/'round44_cell30_R36_weekend_20261104'
if __name__=='__main__':
    assert not (OUT/'delivery.json').exists()
    write(OUT/'plan.json',dict(user_selected_base='Actual official-submitted R36 flow_worst_day; not R41 structural approximation or R43',
        interpretation='weekend-focused retraining to transfer one observed Sunday to future Saturday, not target chasing on Sunday scores',
        r36_replay='all 12 archived expert inputs and original gate weights reproduced cached predictions exactly at1439 and1728',
        retraining='paired from-scratch weekday-target LSTM bases (2000 steps) with equal vs 4x-weekend target head adaptation (500 steps)',
        seeds=[42,1903,2026],origins=[1439,1728],encoder='frozen during adaptation; head L2 to shared base; no external teacher',
        scalers='same weekday-only scale for each paired branch, no reweighted normalization',
        calendar='weekend bit fixed0; branch deployment depends on known target weekday instead',
        final_formula='R36 + 0.25 * clip(mean(weekend)-mean(equal), -0.2*R36, 0.2*R36), only for Saturday/Sunday target rows',
        maximum_relative_change=.05,first_two_friday_rows='unchanged R36',
        assessment='Friday prefix test checks causal training; forced-weekend correction is only a stress test, not weekend validation; no refit based on it',
        no_independent_weekend_holdout=True,no_sunday_score_optimization=True,official_submission=False,
        fidelity='Original R36 experts/gate remain frozen. Newly trained LSTM difference adapter is appended; not full retraining of all R36 pretrained experts.'))
