"""Register bounded two-expert experiments before new forward scores exist."""
from round33_protocol import ROOT,write
OUT=ROOT.parent/'round42_cell30_midrange_20261104'
if __name__=='__main__':
    assert not (OUT/'results.json').exists()
    write(OUT/'plan.json',dict(training='only 1438 Mon-Fri rows from R41; no Sunday file or scores read',
        origins=[432,721,1010],horizon=289,final_origin=1438,
        expert_training='simple LSTM same fixed 2000 steps, seeds42/1903; Timestral pinned raw quantiles',
        comparisons=['Timestral','pure_LSTM','half_mix','high_only_fixed','high_only_learned','middle_plain','middle_quantile','middle_history'],
        high_gate='both expert predictions above 1e6; linear ramp to 2e6; LSTM delta clipped to 20% of Timestral',
        middle_gate='log triangle from 300000 to 1000000, peak at geometric midpoint',
        quantile_guard='attenuate middle correction if Timestral q75 exceeds 1e6; zero by 1.3e6',
        history_guard='same attenuation from prefix-only same-clock historical q75',
        parameters='alpha in [0,.5], beta in [0,1]; prior alpha=.25,beta=0; middle delta <=10%',
        fitting='worst normalized training-day risk; L2 .01; five excluded destination cell groups; only complete preceding disjoint windows',
        protected_training_risks=['global_MAE','global_RMSE','high_MAE','high_RMSE','middle_MAE'],
        cold_start='fixed high gate; no supervised gate before first complete window',
        promotion='>=4 pooled official metrics improve over Timestral; global and high MAE/RMSE no regression; middle MAE improves in >=2 of3 days; mean-five improves in >=2 of3 days',
        limits='only three previously exposed weekday blocks; Sunday motivated hypothesis but is not reused for selection or evaluation; no fresh independent holdout',
        official_submission=False,sunday_evaluation=False,search='fixed recipes, no post-score parameter search'))
