"""Archive the actual selected model inputs, parameters and complete trial log."""
from pathlib import Path
import sys,json,shutil,hashlib,zipfile
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import OLD,PREV,ORIGINS,PRIMARY,H
from importlib.metadata import distributions
SELECTED=BASE/'work/cell30_guarded_calibrated_20261106_v2'
TEMP=BASE/'work/cell30_temporal_fusion_20261106_v1'
CROSS=BASE/'work/cell30_cross_cell_chronos_20261106_v1'
EXT=BASE/'work/cell30_external_fusion_replay_v1/experiment_v1'
LORA=BASE/'work/cell30_chronos_lora_v1'
OUT=BASE/'work/cell30_guarded_candidate_release_20261106'
MODEL='joint_cells_temporal_minimax'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def copy(src,dst):
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def ridge_fit(prefix):
    log=np.log1p(np.maximum(prefix,0));t=np.arange(288,len(log));coeff=[];intercept=[];pred=np.empty((H,30))
    for cell in range(30):
        x=np.column_stack([log[t-1,cell],log[t-2,cell],log[t-288,cell]])
        model=Ridge(alpha=1.).fit(x,log[t,cell]);coeff.append(model.coef_.tolist());intercept.append(float(model.intercept_))
        series=list(log[:,cell]);forecast=[]
        for _ in range(H):
            value=float(model.predict(np.array([[series[-1],series[-2],series[-288]]]))[0]);series.append(value);forecast.append(value)
        pred[:,cell]=np.maximum(np.expm1(forecast),0)
    return pred,dict(alpha=1.,period=288,lags=[1,2,288],coef=coeff,intercept=intercept)

def main():
    assert not (OUT/'manifest.json').exists()
    OUT.mkdir(parents=True,exist_ok=True)
    evaluation=json.loads((SELECTED/'evaluation.json').read_text());chosen=next(r for r in evaluation['variants'] if r['model']==MODEL);assert chosen['gate_passed']
    copy(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv',OUT/'data/train.csv')
    copy(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv',OUT/'data/test_template.csv')
    values=pd.read_csv(OUT/'data/train.csv').iloc[:,1:].to_numpy(float)
    audit=[]
    for o in ORIGINS:
        folder=OUT/f'origins/{o}'
        copy(PREV/f'features/{o}/anchor.npy',folder/'anchor.npy')
        copy(PREV/f'features/{o}/r83.npy',folder/'r83.npy')
        copy(TEMP/f'features/{o}/full_shared.npy',folder/'temporal_features.npy')
        copy(TEMP/f'models/full_shared_minimax/{o}.json',folder/'temporal_parameters.json')
        copy(OLD/f'round48_cell30_causal_state_20261104/gpu/foundation/chronos/raw/{o}/quantiles.npy',folder/'independent_frozen_quantiles.npy')
        tags=['frozen'] if o==336 else ['adapted_s42','adapted_s1903']
        for tag in tags:
            copy(CROSS/f'quantiles/{o}/joint_cells/{tag}/quantiles.npy',folder/(tag+'_quantiles.npy'))
            copy(CROSS/f'quantiles/{o}/joint_cells/{tag}/complete.json',folder/(tag+'_provenance.json'))
        copy(EXT/f'expert_predictions/{o}/ridge.npy',folder/'ridge_prediction.npy')
        copy(EXT/f'expert_predictions/{o}/daily.npy',folder/'daily_prediction.npy')
        copy(SELECTED/f'predictions/{o}/{MODEL}.npy',folder/'expected_prediction.npy')
        rebuilt,ridge=ridge_fit(values[:o]);expected=np.load(folder/'ridge_prediction.npy')
        difference=float(np.max(abs(rebuilt-expected)));np.testing.assert_allclose(rebuilt,expected,rtol=1e-12,atol=1e-7)
        write(folder/'ridge_parameters.json',dict(origin=o,last_training_label=o-1,**ridge))
        audit.append(dict(origin=o,ridge_refit_max_absolute_difference=difference,features_shape=list(np.load(folder/'temporal_features.npy').shape)))
        if o!=336:
            for seed in [42,1903]:
                for step in [100,300]:
                    info=json.loads((LORA/f'predictions/{o}/step{step}/s{seed}/complete.json').read_text());src=LORA/info['adapter']
                    assert info['max_training_label']<o and info['adapter_sha256']==sha(src/'adapter_model.safetensors')
                    for name in ['adapter_config.json','adapter_model.safetensors']:
                        copy(src/name,OUT/f'adapters/{o}/step{step}/s{seed}'/name)
                    write(OUT/f'adapters/{o}/step{step}/s{seed}/provenance.json',info)
    copy(SELECTED/f'submissions/CELL30_GUARDED_{MODEL}.csv',OUT/'CELL30_GUARDED_JOINT_RIDGE_RESEARCH.csv')
    copy(SELECTED/'evaluation.json',OUT/'selected_evaluation.json')
    sources=['train_temporal_fusion_20261106.py','horizon_bridge_20261106.py','risk_horizon_fusion_20261106.py',
       'train_complementary_meta_20261106.py','train_direct_short_20261106.py','cross_cell_chronos_20261106.py',
       'train_regime_meta_20261106.py','equal_joint_regime_20261106.py','equal_joint_ridge_20261106.py',
       'bounded_joint_ridge_20261106.py','guarded_calibrated_ensemble_20261106_v1.py','guarded_calibrated_ensemble_20261106.py',
       'refit_full_chain_20261106.py','refit_full_chain_20261106_original.py','refit_full_chain_20261106_dirfix.py',
       'chronos_lora_validation.py','evaluate_chronos_lora.py','package_guarded_candidate_20261106.py']
    for name in sources:copy(BASE/'incoming'/name,OUT/'research_sources'/name)
    experiments=['cell30_full_chain_refit_20261106','cell30_temporal_fusion_20261106_v1','cell30_horizon_bridge_20261106_v2',
       'cell30_risk_horizon_fusion_20261106_v1','cell30_complementary_meta_20261106_v1','cell30_direct_short_20261106_v1',
       'cell30_cross_cell_chronos_20261106_v1','cell30_regime_meta_20261106_v1','cell30_joint_regime_equal_20261106_v1',
       'cell30_joint_ridge_equal_20261106_v1','cell30_bounded_joint_ridge_20261106_v1',
       'cell30_guarded_calibrated_20261106_v1','cell30_guarded_calibrated_20261106_v2']
    registry=[]
    for name in experiments:
        folder=BASE/'work'/name
        for item in ['plan.json','evaluation.json']:
            copy(folder/item,OUT/'experiments'/name/item)
        result=json.loads((folder/'evaluation.json').read_text());rows=result.get('variants',result.get('rows',[]))
        registry.append(dict(experiment=name,variant_count=len(rows),gate_passed=result.get('gate_passed',result.get('comprehensive_gate_passed_variants',[]))))
    write(OUT/'experiment_registry.json',registry)
    write(OUT/'metadata.json',dict(selected_model=MODEL,origins=ORIGINS,primary=PRIMARY,model=chosen,
      formula='0.9*guarded_joint_Ridge_core + 0.1*temporally_fitted_minimax_calibration',
      baseline='Previous LoRA causal-selected; R83 fallback only336/625',ridge_refit_audit=audit,
      replay='Cached same-prefix inputs plus actual saved parameters; not a standalone27-parameter replacement for seven upstream pretrained models',
      post_selection_development=True,history_previously_explored=True,independent_hidden_test=False,
      official_score_available=False,automatic_submission=False))
    (OUT/'environment.lock.txt').write_text('\n'.join(sorted(d.metadata['Name']+'=='+d.version for d in distributions()))+'\n')
    manifest={str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and not any(part.startswith('.!!!') for part in p.relative_to(OUT).parts)}
    write(OUT/'manifest.json',manifest)
    archive=BASE/'artifacts/cell30_guarded_candidate_20261106.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for relative in list(manifest)+['manifest.json']:z.write(OUT/relative,relative)
    archive.with_name(archive.name+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),selected=chosen,audit=audit),ensure_ascii=False))
if __name__=='__main__':main()
