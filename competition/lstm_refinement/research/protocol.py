from dataclasses import replace
from .model import Config

def matrix():
    base=Config(name='control',seasonal=False,loss='pinball')
    changes=[
        ('control',{}),
        ('quantile30',{'quantile':.3}),('quantile50',{'quantile':.5}),('quantile60',{'quantile':.6}),
        ('metric25',{'metric_weight':.25}),('metric75',{'metric_weight':.75}),
        ('peak05',{'peak_weight':.5}),('peak15',{'peak_weight':1.5}),
        ('scale05',{'scale_weight':.5}),
        ('partial',{'partial_targets':True}),
        ('partial_q50',{'partial_targets':True,'quantile':.5}),
        ('partial_metric25',{'partial_targets':True,'metric_weight':.25}),
        ('partial_recency1',{'partial_targets':True,'recency_weight':1}),
        ('partial_stride3',{'partial_targets':True,'stride':3}),
        ('dense_full_stride3',{'stride':3}),
        ('season_context',{'seasonal_context':True}),
        ('context_partial',{'seasonal_context':True,'partial_targets':True}),
        ('context_metric25',{'seasonal_context':True,'metric_weight':.25}),
        ('without_multiscale',{'multiscale':False}),
        ('context_partial_single_scale',{'seasonal_context':True,'partial_targets':True,'multiscale':False}),
        ('context_partial_width128',{'seasonal_context':True,'partial_targets':True,'hidden':128}),
        ('context_partial_dropout20',{'seasonal_context':True,'partial_targets':True,'dropout':.2}),
        ('partial_batch128',{'partial_targets':True,'batch_size':128}),
        ('context_partial_history144',{'seasonal_context':True,'partial_targets':True,'lookback':144}),
    ]
    return [replace(base,name=name,**kwargs) for name,kwargs in changes]

AMENDMENT={
 'reason':'User requested another optimization iteration after v2 historical results had been disclosed.',
 'audit_is_exposed':True,
 'selection_origins':[720,864,1008],
 'repeated_historical_origin':1439,
 'official_forecast_origin':1728,
 'do_not_claim_blind_test':True,
 'scratch_only':True,
 'hypotheses':['Known partial labels improve recent-history coverage without inventing future truth.',
               'Quantile and raw-error objectives trade relative error against peaks.',
               'Historical same-clock profiles help future queries attend to relevant patterns.',
               'Loss scale/recency and regularization may matter more than capacity.'],
 'screen_epochs':20,'extended_epochs':80,'patience':12,
 'top_to_extend':4,'top_to_repeat':2,'seeds':[42,1903,2026],
 'candidate_modes':['seed42','mean_three_seeds','equal_mean_of_top_two_seed_ensembles','previous_v2_frozen'],
 'selection_rule':'mean five metric ratios across the same development origins; ties worst ratio then parameters',
 'partial_loss':'Only observed targets, inverse horizon coverage, safe placeholder for missing values.',
 'audit_policy':'Select and freeze on development only; repeated audit afterward cannot establish fresh generalization.',
 'budget':'Shared original 48 GPU-hour cap; no second server.',
}
