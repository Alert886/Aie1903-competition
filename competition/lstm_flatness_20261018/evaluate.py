"""Pre-registration and DEV-only selection; diagnostic controls cannot qualify."""
import argparse,dataclasses,json,time
import numpy as np
import flatness as f

a=f.a
KEYS=['MAE','RMSE','MAPE','M3','M6']
REFS={'bestpure':'lstm_refine_20261018/runs/cache_final/head09_alpha0p25',
    'pure9':'lstm_accuracy_next/runs/final/ensemble/equal_average',
    'published_hybrid':'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'}


def vec(y,p):
    metrics=a.metrics(y,p);return np.array([metrics[k] for k in KEYS])


def describe(ratio):
    return {'mean_ratio':float(ratio.mean()),'mean_gain_percent':float((1-ratio.mean())*100),
        'mean_metric_gain_percent':dict(zip(KEYS,((1-ratio.mean(0))*100).tolist())),
        'improved_metrics':int((ratio.mean(0)<1-f.EPS).sum()),'winning_windows':int((ratio.mean(1)<1-f.EPS).sum()),
        'worst_metric_regression_percent':float((ratio.max()-1)*100),'ratios':ratio.tolist()}


def register():
    p=f.ROOT/'protocol.json';assert not p.exists()
    protocol={'created_epoch':time.time(),'mechanism':'SAM plus fixed EMA and arithmetic weight trajectory readouts on randomly initialized pure LSTM',
        'development':f.DEV,'confirmation':f.CONF,'all_origins':f.ALL,'selection_seed':42,'final_seeds':f.SEEDS,
        'configs':[dataclasses.asdict(c) for c in f.configurations()], 'fixed_macro_checkpoints':f.STEPS,
        'selection_trajectories':6,'diagnostic_trajectories':2,'readouts':f.READOUTS,
        'development_candidate_count':36,'diagnostic_candidate_count':4,
        'architecture':'Unchanged normal/mq heads, prior .5, width128, patch12, shared multiscale LSTM, history-only peers; no BatchNorm',
        'training_data':'Only competition raw prefix before each origin; no external weights/data/predictions/teacher/distillation',
        'initialization':'All trajectories and controls from identical random initialization within head/seed; no existing trained checkpoint is loaded',
        'optimization':'AdamW lr1e-4 weight_decay.01, FP32, constant learning rate, same loss/window sampler/dropout across methods; no augmentation',
        'sam':'Two forward/backward passes on the same batch and same dropout seed. First unclipped full-parameter gradient g defines e=rho*g/(globalL2(g)+1e-12), rho .02/.05. Copy original parameter tensors back exactly in finally. Clip only second gradient to1.0 then AdamW.step on restored weights; no Adam state update during ascent.',
        'ema':'Initialize from post-update step50, count1; for each step51..T use avg=.98*avg+.02*current in native float32; count=T-49. Integer buffers copy current.',
        'swa':'Initialize from post-update step50,count1; at60,70,...T equal running average avg+=(current-avg)/(old_count+1); count=(T-50)//10+1. Integer buffers copy latest sampled state. No cycle/high-learning-rate switch; this is arithmetic averaging of AdamW/SAM trajectories, not a reproduction of paper SGD schedule.',
        'matched_same_updates':'Raw AdamW same head,macro steps,samples,initialization and dropout, one update per macro step. Weight readouts also compared with raw of their own trajectory.',
        'matched_two_pass':'Diagnostic AdamW2x from same random initialization: two sequential ordinary AdamW updates on each identical macro-batch/dropout. Has 2T updates and2T forward/backward passes; SAM has T updates and2T passes. These four raw control rows cannot qualify or be selected.',
        'randomness':'CPU window generator seed=seed*100000+origin; forward dropout seed=seed*10000000+origin*1000+macrostep; reset identically for both SAM passes and both diagnostic updates; next macro-step independent of readout construction.',
        'causal_features':'All fold normalizers and loss scales use raw[:origin]; internal seasonal features strictly before their own sample cutoff. Future calendar allowed; future traffic labels masked. Step289 same phase reads visible historical days only.',
        'references':REFS,'reference_dev_hashes':{f'{path}/{o}.npy':a.sha(f.PROJECT/path/f'{o}.npy') for path in REFS.values() for o in f.DEV},
        'selection_reference':'bestpure','numerical_ratio_tolerance':f.EPS,
        'selection':'Candidate-only eligibility: mean_ratio<1-1e-8,>=4 mean metrics improved by>1e-8,>=2/3 DEV windows improved by>1e-8,all fold-metric ratios<=1.02+1e-8. Prefer5 means,lower mean ratio,worst ratio,fewer optimizer updates,lexical ID. Freeze at most2 distinct predictions; no post-result combination or checkpoint additions.',
        'conditional_final':'Only nonempty freeze permits fixed recipe/readout/checkpoint seeds42/1903/2026, matched controls, one CONF evaluation and1728 predictions; no reselection from extra seeds/CONF. Empty freeze stops without CONF/ALL7.',
        'gpu_cap_seconds':3600,'gpu_permission':'Separate runs/gpu_authorization.json must pin this protocol SHA and parent authorization after CPU checks',
        'sources':[{'paper':'https://arxiv.org/abs/2010.01412','official_code':'https://github.com/google-research/sam/blob/main/sam_jax/training_utils/flax_training.py'},
            {'paper':'https://arxiv.org/abs/1803.05407','official_code':'https://github.com/timgaripov/swa/blob/master/utils.py'},
            {'docs':'https://docs.pytorch.org/docs/2.11/generated/torch.optim.swa_utils.AveragedModel.html'},
            {'investigated_not_in_matrix':'https://proceedings.mlr.press/v139/kwon21b.html','official_code':'https://github.com/shi27feng/ASAM'}],
        'limits':'No guarantee from vision benchmarks to this forecasting task. Six days and overlapping/historically exposed windows, not blind tests. Gradient-neighborhood robustness is a hypothesis, not proof of flatter minima or generalization.',
        'data_fingerprint':a.Data().fingerprint}
    a.write_json(p,protocol);a.write_json(f.ROOT/'runs/registration.json',{'created_epoch':time.time(),'sources':f.stamp()})
    print(json.dumps({'protocol_sha256':a.sha(p),'registration_sha256':a.sha(f.ROOT/'runs/registration.json'),'candidates':36,'diagnostics':4}))


def load(cfg,origin,readout,step):
    path=f.folder(cfg,origin);meta=a.read_json(path/'complete.json')
    assert meta['identity']['sources']==f.stamp() and meta['identity']['config']==dataclasses.asdict(cfg)
    pred=np.load(path/f'{readout}_{step:04}.npy')
    assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
    return pred,meta


def select():
    protocol=f.validate();assert not (f.ROOT/'runs/frozen.json').exists()
    for name,h in protocol['reference_dev_hashes'].items():assert a.sha(f.PROJECT/name)==h
    data=a.Data();ys=[data.values[o:o+289] for o in f.DEV]
    references={key:np.stack([vec(y,np.load(f.PROJECT/path/f'{o}.npy')) for y,o in zip(ys,f.DEV)]) for key,path in REFS.items()}
    rows=[];predictions={};configs=f.configurations()
    for cfg in configs:
        control=next(c for c in configs if c.head==cfg.head and c.optimizer_kind=='adamw')
        double=next(c for c in configs if c.head==cfg.head and c.optimizer_kind=='adamw2x')
        for step in f.STEPS:
            for readout in ['raw'] if cfg.diagnostic_only else f.READOUTS:
                pred=[];normal_scores=[];double_scores=[];raw_scores=[];hashes={}
                for y,o in zip(ys,f.DEV):
                    value,meta=load(cfg,o,readout,step);ordinary,control_meta=load(control,o,'raw',step)
                    twice,double_meta=load(double,o,'raw',step);raw,_=load(cfg,o,'raw',step)
                    for key in ['initial_state_sha256','sampler_sha256']:
                        assert meta['identity'][key]==control_meta['identity'][key]==double_meta['identity'][key]
                    pred.append(value);normal_scores.append(vec(y,ordinary));double_scores.append(vec(y,twice));raw_scores.append(vec(y,raw))
                    for name in [f'{readout}_{step:04}.npy',f'{readout}_{step:04}.pt','complete.json']:
                        path=f.folder(cfg,o)/name;hashes[str(path.relative_to(f.ROOT)).replace('\\','/')]=a.sha(path)
                scores=np.stack([vec(y,p) for y,p in zip(ys,pred)])
                refs={**references,'matched_same_updates':np.stack(normal_scores),'adamw_two_pass_diagnostic':np.stack(double_scores),'same_trajectory_raw':np.stack(raw_scores)}
                identifier=f'{cfg.name}_{readout}_step{step}'
                rows.append({'id':identifier,'config':dataclasses.asdict(cfg),'steps':step,'readout':readout,'diagnostic_only':cfg.diagnostic_only,
                    'comparisons':{key:describe(scores/reference) for key,reference in refs.items()},'input_hashes':hashes})
                predictions[identifier]=np.stack(pred)
    assert len(rows)==40 and sum(not r['diagnostic_only'] for r in rows)==36
    def eligible(row):
        x=row['comparisons']['bestpure']
        return not row['diagnostic_only'] and x['mean_ratio']<1-f.EPS and x['improved_metrics']>=4 and x['winning_windows']>=2 and np.max(x['ratios'])<=1.02+f.EPS
    ranked=sorted([r for r in rows if eligible(r)],key=lambda r:(r['comparisons']['bestpure']['improved_metrics']!=5,
        r['comparisons']['bestpure']['mean_ratio'],r['comparisons']['bestpure']['worst_metric_regression_percent'],r['steps'],r['id']))
    chosen=[]
    for row in ranked:
        if all(not np.allclose(predictions[row['id']],predictions[old['id']],rtol=0,atol=1e-6) for old in chosen):chosen.append(row)
        if len(chosen)==2:break
    a.write_json(f.ROOT/'runs/all_dev_results.json',rows)
    for row in chosen:
        for o,p in zip(f.DEV,predictions[row['id']]):
            path=f.ROOT/f'runs/final/{row["id"]}/42/{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
    a.write_json(f.ROOT/'runs/frozen.json',{'sources':f.stamp(),'created_epoch':time.time(),'development_only':True,
        'ranking':[r['id'] for r in ranked],'candidates':chosen,'diagnostic_controls_excluded':True,'empty_means_stop':True})
    print(json.dumps({'rows':len(rows),'eligible':len(ranked),'frozen':[r['id'] for r in chosen]}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','select']);args=p.parse_args();globals()[args.mode]()
