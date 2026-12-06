"""Cell30: fixed anchors, complete-label purging and forward-only selection.

All dates have already been explored. This repairs the NEW selection layer;
it does not retroactively make inherited expert caches independent holdouts.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / 'round33_cell30_validation_20261103'
ORIGINS = (576, 720, 864, 1008, 1152, 1439)
ALL = ORIGINS + (1728,)
OUTER = (576, 1008, 1439)
H = 289
METRICS = ('MAE', 'RMSE', 'MAPE', 'MAPE_ge_300000', 'MAPE_ge_1000000')
PRIMARY = ROOT.parent/'round27_cell30_20261103/recovery'
ANTI = ROOT/'runs/cell30/reference_recovery_20261101'

def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def data():
    train=pd.read_csv(ROOT/'data/cell30/cell_30_train.csv')
    test=pd.read_csv(ROOT/'data/cell30/cell_30_test.csv')
    assert train.shape==(1728,31) and test.shape==(289,31)
    return train.iloc[:,1:].to_numpy(dtype=float), train, test

def disjoint(origins, horizon=H):
    """Deterministic earliest-first schedule; never chosen using scores."""
    result=[]
    for o in sorted(set(map(int,origins))):
        if not result or o>=result[-1]+horizon: result.append(o)
    return result

def mature_origins(at, origins=ORIGINS):
    # [s,s+H) must have completely ended before forecasting row `at`.
    return disjoint([s for s in origins if s+H<=at])

def assert_separate(train_origins, validation_origins):
    for t in train_origins:
        for v in validation_origins:
            if max(t,v)<min(t+H,v+H):
                raise ValueError(f'Label overlap: training origin {t}, validation origin {v}')

def metrics(y,p):
    assert y.shape==p.shape and np.isfinite(p).all() and np.isfinite(y).all()
    assert (y>=0).all() and (p>=0).all()
    e=abs(y-p)
    return np.array([e.mean(),np.sqrt(np.mean(e*e)),*[100*np.mean(e[m]/y[m]) if m.any() else 0.
        for m in [y>0,y>=3e5,y>=1e6]]])

def anchor(): return {o:np.load(PRIMARY/f'prediction_{o}.npy') for o in ALL}
def anti(): return {o:np.load(ANTI/f'latest_{o}.npy') for o in ALL}

def evaluate(y,predictions,reference,origins=OUTER):
    assert disjoint(origins)==list(origins), 'Primary evaluation windows must not overlap'
    s=np.array([metrics(y[o:o+H],predictions[o]) for o in origins])
    b=np.array([metrics(y[o:o+H],reference[o]) for o in origins])
    yy=np.concatenate([y[o:o+H] for o in origins])
    pp=np.concatenate([predictions[o] for o in origins]);bb=np.concatenate([reference[o] for o in origins])
    pooled=metrics(yy,pp);bp=metrics(yy,bb)
    gains=100*(1-pooled/bp);fold_gains=100*(1-s/b)
    dualwins=int((fold_gains[:,:2]>0).all(1).sum())
    return dict(origins=list(origins),scores=s.tolist(),reference_scores=b.tolist(),
        pooled_metrics=dict(zip(METRICS,pooled.tolist())),reference_pooled=dict(zip(METRICS,bp.tolist())),
        pooled_gains=dict(zip(METRICS,gains.tolist())),mean_fold_gains=dict(zip(METRICS,fold_gains.mean(0).tolist())),
        fold_gains=fold_gains.tolist(),both_metric_fold_wins=dualwins,
        reaches_5pct_historical=bool((gains[:2]>=5).all() and (fold_gains[:,:2].mean(0)>=5).all() and dualwins>len(origins)/2),
        independent_hidden_test=False)

def select(at,y,pool,reference,min_windows=2,allow_cold_start_ties=False):
    """Select one already causal recipe using only mature, disjoint windows.

    A fixed pessimistic score protects BOTH metrics on EVERY inner block.
    No partial-day label slices, final scores, or outer labels are accepted.
    """
    inner=mature_origins(at)
    assert_separate(inner,[at])
    if len(inner)<min_windows:
        return 'early_rebuilt',dict(origin=at,inner=inner,reason='insufficient_complete_inner_windows',selected='early_rebuilt')
    yy=np.concatenate([y[s:s+H] for s in inner])
    baseline=metrics(yy,np.concatenate([reference[s] for s in inner]))[:2]
    ranked=[]
    for name,preds in sorted(pool.items()):
        if name=='early_rebuilt': continue
        ratios=np.array([metrics(y[s:s+H],preds[s])[:2]/metrics(y[s:s+H],reference[s])[:2] for s in inner])
        pooled=metrics(yy,np.concatenate([preds[s] for s in inner]))[:2]/baseline
        # Improvement must survive every complete inner window; no tuning of this rule after results.
        # Round33's original behavior remains the default for archive replay.
        # The Round34 study allows exact baseline ties on cold-start blocks;
        # otherwise every learned gate is excluded because its first block MUST fall back.
        safe=np.all(ratios<=1+1e-10) if allow_cold_start_ties else np.all(ratios<1-1e-8)
        accepted=bool(safe and np.all(pooled<1-1e-8))
        ranked.append(dict(name=name,accepted=accepted,worst_ratio=float(ratios.max()),pooled_ratios=pooled.tolist()))
    eligible=[r for r in ranked if r['accepted']]
    chosen=min(eligible,key=lambda r:(r['worst_ratio'],sum(r['pooled_ratios']),r['name']))['name'] if eligible else 'early_rebuilt'
    return chosen,dict(origin=at,inner=inner,selection_last_label=max(inner)+H-1,
        selected=chosen,reason='inner_dual_dominance' if eligible else 'no_candidate_passed',candidates=ranked)

def register(candidates):
    OUT.mkdir(exist_ok=True)
    manifest=dict(version=1,track='cell30',horizon=H,outer=list(OUTER),available_origins=list(ORIGINS),
        fixed_primary='early_rebuilt; original recipe retrained, NOT original final_fusion weights',
        primary_hashes={str(o):sha(PRIMARY/f'prediction_{o}.npy') for o in ALL},
        secondary='early anti_overfit, frozen reference_recovery outputs',
        secondary_hashes={str(o):sha(ANTI/f'latest_{o}.npy') for o in ALL},
        original_csv_sha256=sha(PRIMARY/'cell30_final_fusion_submission.csv'),
        original_official={'MAE':429484.1527,'RMSE':871674.8554},
        official_5pct_targets={'MAE':429484.1527*.95,'RMSE':871674.8554*.95},
        selection='complete 289-step disjoint inner windows; >=2; both risks better in every inner block; otherwise fixed anchor',
        candidates=candidates,outer_scores_used_for_selection=False,all_history_previously_exposed=True,
        qualification='both pooled and mean-fold MAE/RMSE gains >=5%; majority outer blocks both improve; also compare frozen anti anchor',
        automatic_submission=False,data_sha256=sha(ROOT/'data/cell30/cell_30_train.csv'))
    path=OUT/'protocol.json'
    if path.exists():
        if read(path)!=manifest: raise RuntimeError('Frozen protocol changed; create a separately named study')
    else: write(path,manifest)
    return manifest
