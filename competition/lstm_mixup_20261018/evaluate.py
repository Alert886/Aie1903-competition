"""Registration and36-candidate DEV selection, isolated from model training."""
import argparse, dataclasses, json, time
import numpy as np
import mixup as m

a=m.a
KEYS=['MAE','RMSE','MAPE','M3','M6']
EPS=1e-8
REFS={'bestpure':'lstm_refine_20261018/runs/cache_final/head09_alpha0p25',
      'pure9':'lstm_accuracy_next/runs/final/ensemble/equal_average',
      'published_hybrid':'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'}


def vec(y,p):
    v=a.metrics(y,p);return np.array([v[k] for k in KEYS])


def describe(r):
    mean=r.mean(0)
    return {'mean_ratio':float(r.mean()),'mean_gain_percent':float((1-r.mean())*100),
        'mean_metric_gain_percent':dict(zip(KEYS,((1-mean)*100).tolist())),
        'improved_metrics':int((mean<1-EPS).sum()),'winning_windows':int((r.mean(1)<1-EPS).sum()),
        'worst_metric_regression_percent':float((r.max()-1)*100),'ratios':r.tolist()}


def register():
    path=m.ROOT/'protocol.json';assert not path.exists()
    hashes={f'{p}/{o}.npy':a.sha(m.PROJECT/p/f'{o}.npy') for p in REFS.values() for o in m.DEV}
    p={'created_epoch':time.time(),'mechanism':'Symmetric raw same-time cell trajectory mixup, followed by complete feature recomputation',
       'sources':[{'paper':'https://arxiv.org/abs/1710.09412','use':'Convex input/target interpolation'},
        {'paper':'https://arxiv.org/abs/2210.05775','official_code':'https://github.com/huaxiuyao/C-Mixup/blob/main/src/algorithm.py',
         'inspected_code_sha256':'54d6a6ee7634f4bcb22e05757d48c81ecfef3e0d901ea48f8172acc9f7846b31',
         'use':'Similar-pair regression motivation only; our prefix-history pairing is not their label-KDE algorithm or theorem'},
        {'paper':'https://cdn.amazon.science/cc/44/d75b51c147e2917ed1479a872d4e/improving-time-series-forecasting-with-mixup-data-augmentation.pdf',
         'use':'Forecasting numerical/categorical mixup and static/dynamic distinction; no external code, weight, data, teacher or prediction reused'}],
       'development':m.DEV,'confirmation':m.CONF,'all_origins':m.ALL,'selection_seed':42,'final_seeds':m.SEEDS,
       'configs':[dataclasses.asdict(c) for c in m.configurations()],
       'structure_count':12,'fixed_checkpoints':m.STEPS,'development_candidate_count':36,
       'no_extra_candidates':'No internal head ensemble, weight search, checkpoint insertion or post-result matrix expansion',
       'initialization':'Every head/recipe is freshly randomly initialized; paired recipes of one head use identical initial tensors. No old checkpoints are loaded.',
       'pairing':'Per-fold full visible prefix only. Symmetric disjoint pairs in a seeded random ordering; random02 picks any remaining cell. Similar recipes require log-median distance<=log2 and log-history Pearson correlation>=.5, then uniformly choose among at most8 closest by (1-corr)+(logmedian_difference/log2)^2. No neighbor -> unchanged cell.',
       'mixing':'8 fixed panels per recipe/fold/seed. Each pair gets lambda=max(Beta(alpha,alpha),1-Beta draw) with one draw shared symmetrically; same lambda acts on every raw timestamp and on identity embeddings. Pair symmetry preserves raw total traffic per timestamp. Odd/unpaired cells unchanged.',
       'randomness':'Pair generator seed=seed*100000+origin*10+panel. Independent coefficient generator seed=seed*1000000+origin*100+panel. Window CPU generator seed=seed*100000+origin. Each forward seed=seed*10000000+origin*1000+step. Same formulas across recipes/heads.',
       'schedule':'Odd steps real original panel; even steps cycle panels1..8. none uses real panel on every step. Same4 windows x217cells,1000 total optimizer updates, same clipping1 and dropout.1 in all recipes.',
       'preprocessing':'Raw prefix mixed first, then log1p, full training-prefix per-cell mean/std, all global statistics and seasonal geometric baselines recomputed. No transformed-cache interpolation. Original-prefix scales normalize the five-metric auxiliary objective across all panels.',
       'within_window_boundary':'Pairing and fold normalizers are fitted on raw[:fold_origin], not validation. Each internal seasonal prototype only uses raw timestamps<its own sample origin. Global feature rows are taken only from that sample history, standardized using training-fold statistics. Future calendar features are known; targets>=fold_origin are masked.',
       'identity_embedding':'torch.func.functional_call substitutes matrix @ learned_embedding on synthetic batches, preserving gradient flow. Other model computations and all real-panel inference use the original LSTM architecture.',
       'loss_and_optimizer':'Original point pinball / five quantile / normal NLL heads plus existing canonical normalized five-error surrogate, unchanged per head; AdamW lr1e-4 wd.01 FP32.',
       'references':REFS,'reference_dev_hashes':hashes,'selection_reference':'bestpure',
       'matched_control':'For each head/seed/checkpoint compare same-budget none. Do not mistake improvement over matched single-model control for improvement over bestpure or published hybrid.',
       'numerical_ratio_tolerance':EPS,
       'selection':'Qualify only vs bestpure: mean_ratio<1-1e-8,>=4 mean metrics with ratio<1-1e-8,>=2/3 DEV windows with mean ratio<1-1e-8,each fold-metric ratio<=1.02+1e-8. This is the uniform project numerical tolerance. Prefer5 improved metrics,then mean_ratio,worst ratio,fewer updates,lexical ID. Freeze at most2 distinct predictions. Empty freeze stops without CONF/ALL7.',
       'conditional_final':'Frozen recipe/head/checkpoint only; seeds42/1903/2026 and equal average with no reselection. Matched none retrained for same seeds/budget. CONF576/1152/1439 evaluated once after freeze. Export1728 only for eligible frozen candidates.',
       'no_geographic_claim':'Correlation-based pairing is not geographic topology.',
       'limitations':'Static panels provide finite synthetic variability, not additional independent days. All windows historically exposed/overlap. Single heads face a multi-network bestpure benchmark. No bitwise cross-platform training claim.',
       'gpu_cap_seconds':3600,'gpu_start_status':'Wait for fusion_opt Time-MoE release and parent allocation',
       'data_fingerprint':a.Data().fingerprint}
    a.write_json(path,p);a.write_json(m.ROOT/'runs/registration.json',{'sources':m.stamp(),'created_epoch':time.time()})
    print(json.dumps({'structures':12,'candidates':36,'protocol_sha256':a.sha(path)}))


def select():
    protocol=m.validate();assert not (m.ROOT/'runs/frozen.json').exists()
    for path,h in protocol['reference_dev_hashes'].items():assert a.sha(m.PROJECT/path)==h
    data=a.Data();ys=[data.values[o:o+289] for o in m.DEV]
    ref_scores={k:np.stack([vec(y,np.load(m.PROJECT/p/f'{o}.npy')) for y,o in zip(ys,m.DEV)]) for k,p in REFS.items()}
    rows=[];predictions={}
    for index,cfg in enumerate(m.configurations()):
        control=dataclasses.replace(cfg,recipe='none',name=f'{cfg.head}_none')
        for step in m.STEPS:
            pred=[];matched=[];hashes={}
            for y,o in zip(ys,m.DEV):
                folder=m.folder(cfg,o);meta=a.read_json(folder/'complete.json')
                assert meta['identity']['sources']==m.stamp() and meta['identity']['config']==dataclasses.asdict(cfg)
                cm=a.read_json(m.folder(control,o)/'complete.json')
                assert cm['identity']['initial_state_sha256']==meta['identity']['initial_state_sha256']
                assert cm['identity']['sampler_sha256']==meta['identity']['sampler_sha256']
                p=folder/f'prediction{step:04}.npy';v=np.load(p)
                assert v.shape==(289,217) and np.isfinite(v).all() and (v>=0).all();pred.append(v)
                matched.append(vec(y,np.load(m.folder(control,o)/f'prediction{step:04}.npy')))
                for f in [p,folder/f'step{step:04}.pt',folder/'complete.json']:
                    hashes[str(f.relative_to(m.ROOT)).replace('\\','/')]=a.sha(f)
            metrics=np.stack([vec(y,v) for y,v in zip(ys,pred)])
            identifier=f'{cfg.name}_step{step}'
            comparisons={key:describe(metrics/reference) for key,reference in ref_scores.items()}
            comparisons['matched_none']=describe(metrics/np.stack(matched))
            rows.append({'id':identifier,'config_index':index,'config':dataclasses.asdict(cfg),'steps':step,
                         'comparisons':comparisons,'input_hashes':hashes})
            predictions[identifier]=np.stack(pred)
    def eligible(row):
        x=row['comparisons']['bestpure']
        return x['mean_ratio']<1-EPS and x['improved_metrics']>=4 and x['winning_windows']>=2 and np.max(x['ratios'])<=1.02+EPS
    ranked=sorted([x for x in rows if eligible(x)],key=lambda x:(x['comparisons']['bestpure']['improved_metrics']!=5,
        x['comparisons']['bestpure']['mean_ratio'],x['comparisons']['bestpure']['worst_metric_regression_percent'],x['steps'],x['id']))
    chosen=[]
    for row in ranked:
        if all(not np.allclose(predictions[row['id']],predictions[c['id']],rtol=0,atol=1e-6) for c in chosen):chosen.append(row)
        if len(chosen)==2:break
    a.write_json(m.ROOT/'runs/all_dev_results.json',rows)
    for c in chosen:
        for o,p in zip(m.DEV,predictions[c['id']]):
            path=m.ROOT/f'runs/final/{c["id"]}/42/{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
    a.write_json(m.ROOT/'runs/frozen.json',{'sources':m.stamp(),'development_only':True,'created_epoch':time.time(),
        'ranking':[x['id'] for x in ranked],'candidates':chosen,'empty_means_stop':True})
    print(json.dumps({'candidates':len(rows),'eligible':len(ranked),'frozen':[x['id'] for x in chosen]}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','select']);args=p.parse_args();globals()[args.mode]()
