"""Evaluation is isolated from original-data-only model training."""
import argparse, dataclasses, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import reconstruction as r
from cache_complement import describe, BASE, KEYS, DEV, CONF, ALL, arr, vec

ROOT=Path(__file__).resolve().parent
SEEDS=[42,1903,2026]

def steps(cfg):return [100,300,500,600,700,800,900,1200] if cfg.name.endswith('_supervised') and not cfg.supervised_mask else [100,300,600]
def identity():return {'training_source':r.source_hash(),'evaluator':r.sha(__file__),'cache_evaluator':r.sha(ROOT/'cache_complement.py')}
def register():
    p=ROOT/'ssl_protocol.json';assert not p.exists()
    protocol={'created_epoch':time.time(),'mechanism':'Synchronized masked patch reconstruction pretraining -> LSTM forecast fine-tuning; weights randomly initialized from this dataset only',
      'sources':[{'paper':'https://arxiv.org/abs/2211.14730','official_code':'https://github.com/yuqinie98/PatchTST',
        'use':'Concept of patch masking and pretraining only; no external model code, weights, data, predictions, teachers or distillation'}],
      'development':DEV,'confirmation':CONF,'all_origins':ALL,'seeds':SEEDS,'selection_seed':42,
      'configs':[dataclasses.asdict(c) for c in r.configurations()],
      'mask':'Exactly round(24*0.4)=10 patches of 12 points each, synchronized across all cells. Thus actual mask fraction 10/24, not exactly 0.4.',
      'pretraining':'Only raw log histories at origins 288..cutoff every 6 points including cutoff. No future target needed. Missing patches set to zero before visible-only normalization, peer correlation, smoothing, and global channels. The reconstruction decoder never reads seasonal base, cached global, mu or sd.',
      'augmentation_control_caveat':'The masked-supervised forecast decoder still sees its unmasked causal seasonal base. This does not expose any future forecast labels, but this control is NOT a complete hiding of all historical information. The reconstruction objective is strictly masked.',
      'forecast_training':'Only visible prefix labels; inherited Bank masks all labels >=cutoff. Future calendar features are known. Seasonal step 289 excludes origin and equals phase 1 history.',
      'encoder':'Shared width128, patch12, single-layer LSTM and multiscale1/3/6 memories, original-data-only cross-cell top8 peers; 10 features including mask flag. Same architecture in all controls.',
      'loss':'Masked raw-log target, standardized only by visible window values, squared reconstruction loss. Forecast loss is inherited point pinball or normal NLL + 3x canonical normalized five-error surrogate.',
      'training':'FP32 AdamW lr1e-4 wd.01, windows4, clip1; reset optimizer at pretrain->forecast boundary. This measures pretraining recipe, not optimizer-state continuation.',
      'forecast_checkpoint_selection':[100,300,600],'extra_supervised_matched_control_checkpoints':[500,700,800,900,1200],
      'matching':'For frozen pretraining configurations, compare original supervised same architecture/head/seed at pretraining_steps+forecast_steps; also report equal forecast-step control. Extra matched checkpoints are attribution-only, never used to choose structure.',
      'selection':'24 config/checkpoint pairs scored on DEV only relative to pure9. Pick lowest mean ratio independently for point and normal head, tie by worst ratio then fewer updates. Freeze these two even if they fail so failure can be audited. No external baseline participates in selection. Three seeds and equal averages reported without reselection.',
      'reference_pure9':BASE,'external_evaluation_only':{'original_target':'accuracy_seed_next/runs/objective_blend/equal_average',
        'latest_published':'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'},
      'all_historical_exposed':True,'gpu_cap_seconds':3600,'runtime':'cudnn deterministic=True, benchmark=False, TF32=False; strict deterministic_algorithms not enabled, so bitwise retraining is not claimed',
      'data_fingerprint':r.Data().fingerprint}
    r.write_json(p,protocol);r.write_json(ROOT/'runs/ssl_registration.json',identity())

def validate():
    assert identity()==r.read_json(ROOT/'runs/ssl_registration.json')
    assert r.Data().fingerprint==r.read_json(ROOT/'ssl_protocol.json')['data_fingerprint']

def model_folder(cfg,origin):return ROOT/f'runs/ssl_models/{cfg.name}/{cfg.seed}/{origin}'
def freeze():
    validate();assert not (ROOT/'runs/ssl_frozen.json').exists();data=r.Data()
    bm=np.stack([vec(data.values[o:o+289],arr(BASE,o)) for o in DEV]);rows=[]
    for index,cfg in enumerate(r.configurations()):
        for checkpoint in [100,300,600]:
            rat=[];input_hashes={}
            for j,o in enumerate(DEV):
                folder=model_folder(cfg,o);meta=r.read_json(folder/'complete.json')
                assert meta['identity']['source']==r.source_hash() and meta['identity']['data']==data.fingerprint
                p=folder/f'prediction{checkpoint:04}.npy';pred=np.load(p)
                rat.append(vec(data.values[o:o+289],pred)/bm[j]);input_hashes[str(p.relative_to(ROOT))]=r.sha(p)
                input_hashes[str((folder/f'step{checkpoint:04}.pt').relative_to(ROOT))]=r.sha(folder/f'step{checkpoint:04}.pt')
            rows.append({'config_index':index,'config':dataclasses.asdict(cfg),'forecast_steps':checkpoint,
                'total_updates':cfg.pretrain_steps+checkpoint,'input_hashes':input_hashes,**describe(np.array(rat))})
    chosen=[]
    for head in ['point','normal']:
        best=min([x for x in rows if x['config']['head']==head],key=lambda x:(x['mean_ratio'],x['worst_metric_regression_percent'],x['total_updates']))
        chosen.append(best)
    chosen.sort(key=lambda x:x['mean_ratio'])
    for i,c in enumerate(chosen):c['id']=f'candidate{i}'
    r.write_json(ROOT/'runs/ssl_all_dev_results.json',rows)
    r.write_json(ROOT/'runs/ssl_frozen.json',{'identity':identity(),'development_only':True,'candidates':chosen,'references':{'pure9':BASE}})
    print(json.dumps([{k:v for k,v in c.items() if k not in ['input_hashes','ratios','config']}|{'name':c['config']['name']} for c in chosen],ensure_ascii=False,indent=2))

def candidates():
    validate();f=r.read_json(ROOT/'runs/ssl_frozen.json');assert f['identity']==identity()
    for c in f['candidates']:
        for p,h in c['input_hashes'].items():assert r.sha(ROOT/p)==h
    return f['candidates']

def export(c,seed,origin):
    cfg=r.Config(**c['config']);cfg.seed=seed
    folder=model_folder(cfg,origin);p=np.load(folder/f'prediction{c["forecast_steps"]:04}.npy')
    out=ROOT/f'runs/ssl_final/{c["id"]}/{seed}/{origin}.npy';out.parent.mkdir(parents=True,exist_ok=True);np.save(out,p)
    return p

def run(origins):
    for c in candidates():
        for seed in SEEDS:
            cfg=r.Config(**c['config']);cfg.seed=seed
            for o in origins:r.train(cfg,o,steps(cfg));export(c,seed,o)
        for o in origins:
            p=np.mean([np.load(ROOT/f'runs/ssl_final/{c["id"]}/{s}/{o}.npy') for s in SEEDS],axis=0)
            path=ROOT/f'runs/ssl_final/{c["id"]}/equal_average/{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
    r.write_json(ROOT/f'runs/ssl_export_{"dev" if origins==DEV else "all"}.json',{'identity':identity(),'origins':origins,'seeds':SEEDS,'frozen_sha256':r.sha(ROOT/'runs/ssl_frozen.json')})

def controls():
    configs=r.configurations()
    for c in candidates():
        supervised=next(v for v in configs if v.head==c['config']['head'] and v.name.endswith('_supervised') and not v.supervised_mask)
        for seed in SEEDS:
            cfg=dataclasses.replace(supervised,seed=seed)
            for o in ALL:r.train(cfg,o,steps(cfg))

def report():
    rows=[];data=r.Data();protocol=r.read_json(ROOT/'ssl_protocol.json');refs={'pure9':BASE,**protocol['external_evaluation_only']}
    for c in candidates():
        head=c['config']['head'];control=next(v for v in r.configurations() if v.head==head and v.name==f'{head}_supervised')
        for seed in [*SEEDS,'equal_average']:
            ratios={k:[] for k in [*refs,'same_forecast_steps','same_total_updates']}
            for o in ALL[:-1]:
                pred=np.load(ROOT/f'runs/ssl_final/{c["id"]}/{seed}/{o}.npy');y=data.values[o:o+289];v=vec(y,pred)
                for name,path in refs.items():ratios[name].append(v/vec(y,arr(path,o)))
                for name,step in [('same_forecast_steps',c['forecast_steps']),('same_total_updates',c['total_updates'])]:
                    use=SEEDS if seed=='equal_average' else [seed]
                    cp=np.mean([np.load(ROOT/f'runs/ssl_models/{control.name}/{s}/{o}/prediction{step:04}.npy') for s in use],axis=0)
                    ratios[name].append(v/vec(y,cp))
            rows.append({'id':c['id'],'name':c['config']['name'],'seed':seed,'origins':ALL[:-1],
                'comparisons':{k:describe(np.array(v)) for k,v in ratios.items()}})
    r.write_json(ROOT/'runs/ssl_confirmation.json',rows)
    print(json.dumps([v for v in rows if v['seed']=='equal_average'],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','freeze','dev_seeds','final','controls','report']);a=p.parse_args()
    if a.mode=='dev_seeds':run(DEV)
    elif a.mode=='final':run(ALL)
    else:globals()[a.mode]()
