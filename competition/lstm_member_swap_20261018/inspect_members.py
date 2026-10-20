"""Read-only DEV cache lineage and matched-control audit; no labels or candidate scoring."""
import hashlib,json,re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent;DEV=[720,864,1008];SEEDS=[42,1903,2026]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    provenance={};rows=[]
    def pin(p):
        p=Path(p);provenance[str(p.relative_to(PROJECT)).replace('\\','/')]=sha(p);return p
    def arr(p):
        x=np.load(pin(p),allow_pickle=False);assert x.shape==(289,217) and np.isfinite(x).all() and (x>=0).all();return x
    f=read(pin(PROJECT/'lstm_accuracy_next/runs/frozen.json'));sf=read(pin(PROJECT/'lstm_shapelevel_next/runs/frozen.json'));cf=read(pin(PROJECT/'lstm_refine_20261018/runs/cache_frozen.json'))
    best=next(x for x in cf['candidates'] if x['id']=='head09_alpha0p25')
    assert f['ensemble']['weights']==[.1,.2,.7] and [x['steps'] for x in f['selected']]==[1000,1000,100]
    assert [x['config']['head'] for x in f['selected']]==['point','mq','normal']
    assert best['recipe']=={'lstm_accuracy_next/runs/final/ensemble/equal_average':.75,'lstm_shapelevel_next/runs/final/candidate0/equal_average':.25}
    assert sf['selected'][0]['config']['name']=='recent_log_s13' and sf['selected'][0]['steps']==250
    sourcepaths=[PROJECT/'lstm_accuracy_next/accuracy.py',PROJECT/'lstm_accuracy_next/protocol.json',PROJECT/'lstm_pure_next/pure_lstm.py',PROJECT/'lstm_scratch/lstm_lab/core.py']
    oldsource=hashlib.sha256(''.join(sha(pin(p)) for p in sourcepaths).encode()).hexdigest()
    lowreg=read(pin(PROJECT/'lstm_lowrank_20261018/runs/registration.json'))
    for name,h in lowreg['sources'].items():assert sha(pin(PROJECT/name))==h
    new_configs=['none','isotropic_0p3','orthogonal_0p3'];cfg_differences=[];old_normal_meta=[];same_new_streams=[]
    for o in DEV:
        members=[];seed_ensembles=[]
        for mi,item in enumerate(f['selected']):
            preds=[]
            for seed in SEEDS:
                d=PROJECT/f'lstm_accuracy_next/runs/models/{item["config"]["name"]}/seed{seed}/{o}'
                meta=read(pin(d/'complete.json'));assert meta['identity']['origin']==o and meta['identity']['config']=={**item['config'],'seed':seed} and item['steps'] in meta['identity']['steps'] and meta['identity']['source']==oldsource
                pin(d/f'step{item["steps"]:04}.pt');v=arr(d/f'prediction{item["steps"]:04}.npy');np.testing.assert_array_equal(v,arr(PROJECT/f'lstm_accuracy_next/runs/final/member{mi}/{seed}/{o}.npy'));preds.append(v)
                if mi==2:old_normal_meta.append({'origin':o,'seed':seed,'config':meta['identity']['config'],'stored_training_checkpoints':meta['identity']['steps'],'used_checkpoint':100,'data':meta['identity']['data'],'source':meta['identity']['source']})
            mean=np.mean(preds,axis=0);np.testing.assert_array_equal(mean,arr(PROJECT/f'lstm_accuracy_next/runs/final/member{mi}/equal_average/{o}.npy'));members.append(mean)
        for seed in SEEDS:
            combined=sum(w*arr(PROJECT/f'lstm_accuracy_next/runs/final/member{i}/{seed}/{o}.npy') for i,w in enumerate([.1,.2,.7]))
            np.testing.assert_array_equal(combined,arr(PROJECT/f'lstm_accuracy_next/runs/final/ensemble/{seed}/{o}.npy'));seed_ensembles.append(combined)
        old=arr(PROJECT/f'lstm_accuracy_next/runs/final/ensemble/equal_average/{o}.npy');np.testing.assert_array_equal(np.mean(seed_ensembles,0),old)
        shape=[]
        for seed in SEEDS:
            d=PROJECT/f'lstm_shapelevel_next/runs/models/recent_log_s13/seed{seed}/{o}';meta=read(pin(d/'complete.json'));assert meta['identity']['origin']==o and 250 in meta['identity']['steps'] and meta['identity']['config']=={**sf['selected'][0]['config'],'seed':seed}
            pin(d/'step0250.pt');value=arr(d/'prediction0250.npy');np.testing.assert_array_equal(value,arr(PROJECT/f'lstm_shapelevel_next/runs/final/candidate0/{seed}/{o}.npy'));shape.append(value)
        sm=arr(PROJECT/f'lstm_shapelevel_next/runs/final/candidate0/equal_average/{o}.npy');np.testing.assert_array_equal(np.mean(shape,0),sm)
        baseline=arr(PROJECT/f'lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy');np.testing.assert_array_equal(.75*old+.25*sm,baseline)
        expanded=.075*members[0]+.15*members[1]+.525*members[2]+.25*sm
        np.testing.assert_allclose(expanded,baseline,rtol=1e-14,atol=1e-6)
        new_means={};new_meta={}
        for name in new_configs:
            values=[]
            for seed in SEEDS:
                d=PROJECT/f'lstm_lowrank_20261018/runs/models/{name}/{seed}/{o}';meta=read(pin(d/'complete.json'));new_meta[(name,seed)]=meta
                assert meta['identity']['origin']==o and 100 in meta['identity']['checkpoints'] and meta['identity']['sources']==lowreg['sources']
                oldmeta=next(m for m in old_normal_meta if m['origin']==o and m['seed']==seed)
                assert meta['identity']['data']==oldmeta['data']
                nc=meta['identity']['config'];dif={k:[oldmeta['config'][k],nc[k]] for k in oldmeta['config'] if k!='name' and oldmeta['config'][k]!=nc[k]};assert not dif
                cfg_differences.append({'origin':o,'seed':seed,'new':name,'model_and_loss_config_differences_excluding_name':dif})
                pin(d/'step0100.pt');values.append(arr(d/'step0100.npy'))
            mean=np.stack(values).astype(np.float64).mean(0);np.testing.assert_array_equal(mean,arr(PROJECT/f'lstm_lowrank_20261018/runs/development_mean/{name}_step100_three_seed_mean/{o}.npy'));new_means[name]=mean
        for seed in SEEDS:
            for key in ['initial_state_sha256','sampler_sha256','feature_cache_sha256']:
                hashes=[new_meta[(n,seed)]['identity'][key] for n in new_configs];assert len(set(hashes))==1
            same_new_streams.append({'origin':o,'seed':seed,'initialization_sampler_cache_match':True})
        drift=new_means['none']-members[2]
        rows.append({'origin':o,'expanded_baseline_roundoff_max':float(np.max(np.abs(expanded-baseline))),'none_vs_old_normal_max_abs':float(np.max(np.abs(drift))),'none_vs_old_normal_mean_abs':float(np.mean(np.abs(drift))),'none_equals_old_normal':bool(np.array_equal(new_means['none'],members[2]))})
    dirs=sorted(p for p in PROJECT.glob('lstm_*') if p.is_dir() and p!=ROOT);scanned={};hits=[]
    pat=re.compile(r'member[-_ ]?(?:replac|swap)|normal.*替换|替换.*normal|增量残差|保持.*成员|subtract.*normal|normal.*subtract',re.I)
    for d in dirs:
        files=set(d.glob('*.py'))|set(d.glob('*protocol*.json'))|set(d.glob('README.md'))
        for p in sorted(files):
            if p.name.startswith('.!!!'):continue
            name=str(p.relative_to(PROJECT)).replace('\\','/');scanned[name]=sha(p)
            for i,line in enumerate(p.read_text(encoding='utf-8',errors='replace').splitlines(),1):
                if pat.search(line):hits.append({'path':name,'line':i,'text':line[:500]})
    for p in ['lstm_refine_20261018/cache_complement.py','lstm_accuracy_next/finish_accuracy.py','lstm_accuracy_next/evaluate_accuracy.py','lstm_shapelevel_next/finish_shape.py','lstm_flatness_20261018/flatness.py']:
        pin(PROJECT/p)
    report={'no_gpu':True,'no_target_labels_loaded':True,'no_candidate_scores_computed':True,'CONF_arrays_read':False,
      'baseline':'0.75 * pure9 + 0.25 * shapelevel candidate0; each family mean has seeds42/1903/2026',
      'effective_family_weights':{'point_peer_direct_step1000':.075,'mq_peer_season_step1000':.15,'normal_peer_season_step100':.525,'recent_log_s13_step250':.25},
      'network_count':12,'old_normal':old_normal_meta,'new_model_config_differences':cfg_differences,'strict_new_matched_controls':same_new_streams,
      'lineage_checks':rows,'old_vs_new_random_stream_match':False,
      'random_stream_evidence':{'old':'accuracy.py train uses stateful CUDA torch.randint and dropout RNG shared across successive updates; no saved initial/sampler hash','new':'flatness.sampler uses independent CPU Generator(seed*100000+origin); optimize reseeds forward RNG(seed*10000000+origin*1000+step); shared across none/orthogonal/isotropic'},
      'attribution':'Old normal vs new none is same architecture/data/seed labels/budget but NOT a paired random-trajectory control; only new orthogonal vs new none/isotropic is strict matched.',
      'prior_experiments':'cache_complement mixes whole pure9 with individual head at .1/.25/.5 or reweights old three heads; it does not keep the other pure9 and shapelevel members fixed while replacing normal. No exact replacement study found among scanned files.',
      'scanned_files':scanned,'search_hits':hits,'input_hashes':provenance,'source_sha256':sha(__file__)}
    (ROOT/'research').mkdir(exist_ok=True);(ROOT/'research/member_lineage.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'baseline_weights':report['effective_family_weights'],'networks':12,'lineage':rows,'scanned_files':len(scanned),'search_hits':len(hits),'old_new_random_stream_match':False,'strict_new_paired_runs':len(same_new_streams),'scores_computed':False}))
if __name__=='__main__':main()
