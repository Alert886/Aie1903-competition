from dataclasses import replace
from .model import Config

def matrix():
    base=Config(name='control288',seasonal=False,loss='pinball',partial_targets=True,stride=3,lr=5e-5)
    short={'lookback':144,'early_windows':True}
    changes=[
        ('control288',{}),
        ('control144',{'lookback':144}),
        ('early144',short),
        ('control96',{'lookback':96}),
        ('early96',{'lookback':96,'early_windows':True}),
        ('early144_lr1e4',{**short,'lr':1e-4}),
        ('early144_full_targets',{**short,'partial_targets':False}),
        ('early144_mse',{**short,'loss':'log_mse'}),
        ('early144_q45',{**short,'quantile':.45}),
        ('early144_sqrt_pinball',{**short,'transform':'sqrt'}),
        ('early144_sqrt_mse',{**short,'transform':'sqrt','loss':'log_mse'}),
        ('sqrt288_mse',{'transform':'sqrt','loss':'log_mse'}),
        ('early144_asinh_pinball',{**short,'transform':'asinh'}),
        ('early144_asinh_mse',{**short,'transform':'asinh','loss':'log_mse'}),
        ('asinh288_mse',{'transform':'asinh','loss':'log_mse'}),
        ('early144_metric25',{**short,'metric_weight':.25}),
    ]
    return [replace(base,name=name,**kwargs) for name,kwargs in changes]

AMENDMENT={
 'reason':'User requested continued work after round 3; its frozen candidate and all artifacts remain unchanged.',
 'audit_is_exposed':True,'selection_origins':[720,864,1008],
 'repeated_historical_origin':1439,'official_forecast_origin':1728,
 'do_not_claim_blind_test':True,'scratch_only':True,
 'hypotheses':['Short history permits earlier valid training windows; compare matched old-start controls.',
               'Square-root and train-scaled asinh targets may improve absolute errors while retaining stable scale.',
               'Partial labels and a lower learning rate remain the starting point; loss and context are controlled.'],
 'early_window_policy':'Start at lookback only when explicitly enabled. Unobserved clock slots in historical baseline features use prefix-only geometric level; targets always remain real observations.',
 'transform_policy':'Fit all normalization and asinh per-cell median scales strictly before each fold origin. Transform names log_mse denote normalized transformed-space MSE for backwards CLI compatibility.',
 'screen_epochs':20,'extended_epochs':80,'patience':12,'top_to_extend':4,'top_to_repeat':2,
 'seeds':[42,1903,2026],
 'candidate_modes':['seed42','mean_three_seeds','equal_mean_of_top_two_seed_ensembles','previous_v3_frozen'],
 'selection_rule':'mean five metric ratios across the same development origins; ties worst ratio then parameters',
 'partial_loss':'Observed labels only; inverse horizon coverage; unknown labels have zero gradient.',
 'audit_policy':'Freeze development winner before any repeated historical scoring; never reselect from repeated audit.',
 'budget':'Shared original 48 GPU-hour cap, sequential on the same 5090.',
}
