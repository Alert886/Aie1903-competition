"""Audit all80 saved checkpoints and package the selected historical candidate."""
from pathlib import Path
import sys,json,shutil,hashlib,zipfile,tarfile,importlib.metadata
import numpy as np
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
import evaluate_substantial_20261106 as ev
import evaluate_absolute_bank_20261106 as ab
PACK=BASE/'work/cell30_substantial_release_20261106';ART=BASE/'artifacts'

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def copy(src,dst):
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def write(path,v):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def include(path,root):return path.is_file() and not any(p.startswith('.!!!') for p in path.relative_to(root).parts) and not path.name.endswith('.tmp') and 'trainer' not in path.relative_to(root).parts

def main():
    assert not (PACK/'manifest.json').exists()
    G=ab.OUT/'amplitude10_v1';sources=[('six_teacher_bank',ev.OUT/'evaluation.json'),('event_mixture',ev.OUT/'event_mixture_v1/evaluation.json'),('volatility_event',ev.OUT/'event_mixture_v1/uncertainty_refinement_v1/evaluation.json'),('eight_teacher_bank',ab.OUT/'evaluation.json'),('amplitude10',G/'evaluation.json')]
    registry=[]
    for family,path in sources:
        result=ev.run.joint.read(path)
        assert result['status']=='complete'
        for row in result['variants']:registry.append(dict(family=family,**row))
        copy(path,PACK/f'experiments/{family}/evaluation.json')
        for name in ['plan.json','evaluation_plan.json']:
            if (path.parent/name).is_file():copy(path.parent/name,PACK/f'experiments/{family}/{name}')
    eligible=[r for r in registry if r['gate_passed']]
    best=max(eligible,key=lambda r:min(r['gains_pct'].values()))
    assert best['model']=='amplitude10_flow_minimax',best
    write(PACK/'selection.json',dict(selected=best,selection='Maximum worst pooled metric relative improvement among candidates with five-positive pooled gains and MAE+RMSE wins in at least2/3 unchanged primary windows',practical_target='All five reductions>=0.1%',practical_target_passed=min(best['gains_pct'].values())>=.1,selection_uses_historical_development=True,all_candidates=registry))
    # All80 true checkpoint/prediction pairs verified, not just selected recipes.
    checks=[]
    for label,root in [('substantial',ev.OUT),('absolute',ab.ABS)]:
        for file in sorted((root/'quantiles').rglob('complete.json')):
            if not include(file,root):continue
            meta=ev.run.joint.read(file);o=meta['origin'];adapter=root/meta['adapter']
            assert meta['max_training_label']<o and meta['future_mutation_equal']
            assert sha(file.parent/'quantiles.npy')==meta['prediction_sha256'] and sha(adapter/'adapter_model.safetensors')==meta['adapter_sha256']
            q=np.load(file.parent/'quantiles.npy');assert q.shape==(21,289,30) and np.isfinite(q).all() and (np.diff(q,axis=0)>=0).all()
            checks.append(dict(source=label,origin=o,method=meta['method'],seed=meta['seed'],steps=meta['steps'],adapter_sha256=meta['adapter_sha256'],prediction_sha256=meta['prediction_sha256'],max_training_label=meta['max_training_label'],future_mutation_equal=True))
        for name in ['plan.json','execution_state.json','smoke.json']:
            copy(root/name,PACK/f'experiments/{label}_training/{name}')
    assert len(checks)==80
    write(PACK/'TRAINING_AUDIT.json',dict(status='passed',independent_training_runs=40,verified_adapter_prediction_pairs=80,checks=checks))
    for o in ev.ORIGINS:
        folder=PACK/f'origins/{o}'
        copy(ev.run.REFERENCE/f'predictions/{o}/{ev.run.REFERENCE_NAME}.npy',folder/'reference.npy')
        copy(G/f'predictions/{o}/{best["model"]}.npy',folder/'expected_prediction.npy')
        copy(G/f'models/{best["model"]}/{o}.json',folder/'meta_parameters.json')
        np.save(folder/'raw_reference_quantiles.npy',ev.old.q_load(o,'joint',300))
        copy(ev.OUT/f'controls/{o}/frozen_log_joint/quantiles.npy',folder/'log_reference_quantiles.npy')
        for method in ev.run.METHODS+['raw_risk_absolute']:
            q=ab.absolute_q(o,300) if method=='raw_risk_absolute' else ev.q_load(o,method,300)
            np.save(folder/f'{method}_quantiles.npy',q)
            if o!=336:
                root=ab.ABS if method=='raw_risk_absolute' else ev.OUT
                for seed in ev.run.SEEDS:copy(root/f'quantiles/{o}/{method}/step300/s{seed}/complete.json',folder/f'{method}_s{seed}_provenance.json')
    data=ev.run.joint.OLD/'portal_routes_20261031/data/cell30'
    for name in ['cell_30_train.csv','cell_30_test.csv']:copy(data/name,PACK/name)
    copy(G/f'submissions/CELL30_AMPLITUDE10_{best["model"]}.csv',PACK/'CELL30_SUBSTANTIAL_RESEARCH.csv')
    for name in ['train_substantial_20261106.py','evaluate_substantial_20261106.py','event_mixture_substantial_20261106.py','uncertainty_event_refinement_20261106.py','train_absolute_risk_20261106.py','evaluate_absolute_bank_20261106.py','amplitude_ablation_20261106.py','package_substantial_20261106.py','substantial_model.py','verify_substantial_replay.py','joint_peak_training_20261106.py','chronos_lora_validation.py','train_temporal_fusion_20261106.py','evaluate_joint_peak_20261106.py','refine_joint_peak_20261106.py']:
        copy(BASE/'incoming'/name,PACK/'research_sources'/name)
    copy(ab.OUT/'capacity_diagnostic_only.json',PACK/'experiments/eight_teacher_bank/noncausal_capacity_diagnostic_only.json')
    write(PACK/'runtime_versions.json',{n:importlib.metadata.version(n) for n in ['torch','peft','numpy','pandas','scipy','lightgbm','scikit-learn','chronos-forecasting']})
    write(PACK/'metadata.json',dict(selected_model=best['model'],primary=ev.PRIMARY,origins=ev.ORIGINS,reference=ev.run.REFERENCE_NAME,reference_release='cell30-joint-peak-upgrade-20261106',reference_archive_sha256='65e95ca93f874182ba9df5333e2a73443270b5a4076b198ce90af2a4244a956b',trained_jobs=40,retained_checkpoints=80,selected_step=300,teacher_methods=ev.run.METHODS+['raw_risk_absolute'],base_model='amazon/chronos-2',base_revision='29ec3766d36d6f73f0696f85560a422f50e8498c',base_weight_sha256='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42',limitations='Fixed-origin cached upstream anchor and21-quantile replay. New-date inference requires upstream reference generation, LoRA inference and causal meta refitting; base pretrained weights are not duplicated. Original six days have been repeatedly explored; no independent validation or statistical significance claim.',automatic_submission=False,practical_target_passed=False))
    manifest={p.relative_to(PACK).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(PACK.rglob('*')) if include(p,PACK)}
    write(PACK/'manifest.json',manifest)
    archive=ART/'cell30_substantial_replay_20261106.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in list(manifest)+['manifest.json']:z.write(PACK/name,name)
    full=ART/'cell30_substantial_training_full_20261106.tar.gz'
    with tarfile.open(full,'w:gz',compresslevel=3) as tf:
        for label,root in [('substantial',ev.OUT),('absolute',ab.ABS)]:
            for p in sorted(root.rglob('*')):
                if include(p,root):tf.add(p,arcname=label+'/'+p.relative_to(root).as_posix(),recursive=False)
        for p in sorted((PACK/'research_sources').glob('*.py')):tf.add(p,arcname='research_sources/'+p.name,recursive=False)
    assets=[]
    for path in [archive,full]:
        digest=sha(path);Path(str(path)+'.sha256').write_text(digest+'  '+path.name+'\n')
        assets.append(dict(path=str(path),bytes=path.stat().st_size,sha256=digest))
    result=dict(assets=assets,selected=best,manifest_files=len(manifest),verified_adapter_prediction_pairs=len(checks))
    write(ART/'cell30_substantial_package_record_20261106.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
