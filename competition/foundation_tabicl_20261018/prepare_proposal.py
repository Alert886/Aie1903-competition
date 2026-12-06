"""Research-only preregistration proposal. No data, scores, checkpoint or GPU access."""
from pathlib import Path
import ast,json,hashlib,importlib.metadata as metadata,time,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;RESEARCH=ROOT/'research';PKG=RESEARCH/'package/tabicl'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    pypi=read(RESEARCH/'pypi.json');wheel=next(x for x in pypi['urls'] if x['filename'].endswith('.whl'));hf=read(RESEARCH/'hf_model.json')
    checkpoint=next(x for x in hf['siblings'] if x['rfilename']=='tabicl-regressor-v2-20260212.ckpt');tag=read(RESEARCH/'github_tags.json')[0]
    assert tag['name']=='v2.2.0' and hf['gated'] is False and hf['cardData']['license']=='bsd-3-clause';assert sha(RESEARCH/wheel['filename'])==wheel['digests']['sha256']
    signatures={};compiled=0
    for path in PKG.rglob('*.py'):
        src=path.read_text(encoding='utf-8');tree=ast.parse(src);compile(tree,str(path),'exec');compiled+=1
        for node in ast.walk(tree):
            if isinstance(node,ast.ClassDef) and node.name in ['TabICLRegressor','TabICLForecaster']:
                signatures[node.name]={f.name:[a.arg for a in f.args.args] for f in node.body if isinstance(f,ast.FunctionDef) and f.name in ['__init__','fit','predict','predict_df']}
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in PKG.rglob('*.py')}
    reg=(PKG/'_sklearn/regressor.py').read_text(encoding='utf-8');chain=(PKG/'forecast/transforms/_pipeline.py').read_text(encoding='utf-8');season=(PKG/'forecast/transforms/_seasonality.py').read_text(encoding='utf-8');future=(PKG/'forecast/_preprocessing.py').read_text(encoding='utf-8')
    assert 'weights_only=True' in reg and 'allow_auto_download' in reg
    assert 'Test data should not contain target values' in chain and 'values = values[~np.isnan(values)]' in season
    assert 'periods=prediction_length' in future and 'start_ts = last_ts + freq_offset' in future
    versions={}
    for name in ['torch','numpy','pandas','scipy','scikit-learn','einops','statsmodels','lightgbm','psutil']:
        try:versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:versions[name]=None
    write(ROOT/'interface_static_audit.json',dict(passed=True,scope='AST/API/source causal-boundary audit only; full import and actual model forward pending isolated dependencies and checkpoint approval.',compiled_python_files=compiled,signatures=signatures,versions=versions,
        checkpoint_safe_loader=True,features_require_NaN_future_targets=True,FFT_drops_future_NaNs=True,horizon_from_last_timestamp_plus_frequency=True,no_model_forward=True,no_scoring=True,no_checkpoint_download=True,reviewed_source_sha256=sources))
    proposal=dict(status='proposal_pending_parent_review_not_scored',created_unix=time.time(),family='TabICLv2 median forecasts with matched LightGBM-L1 controls',
        historical_review={'TabPFN_TS':'Investigated only in fusion_frontier, no installation or prediction. Older license/access concern remains relevant for latest gated LOCAL default.', 'TabICL':'No prior experiment found in project source/protocols.'},
        sources={'paper':'https://arxiv.org/abs/2602.11139v2','code':'https://github.com/soda-inria/tabicl','weights':'https://huggingface.co/jingang/TabICL','forecast_origin':'https://arxiv.org/abs/2501.02945'},
        code=dict(package='tabicl',version='2.2.0',tag_revision=tag['commit']['sha'],research_main_revision=read(RESEARCH/'github_commit.json')['sha'],wheel=wheel['filename'],wheel_bytes=wheel['size'],wheel_sha256=wheel['digests']['sha256']),
        model=dict(repository='jingang/TabICL',revision=hf['sha'],filename=checkpoint['rfilename'],bytes=checkpoint['size'],sha256=checkpoint['lfs']['sha256'],gated=False,license='BSD-3-Clause; forecast adapter source is Apache-2.0',downloaded=False),
        privacy=dict(inference='LOCAL only',data_upload=False,allow_auto_download=False,telemetry_disabled=['HF_HUB_DISABLE_TELEMETRY=1','DO_NOT_TRACK=1','TABPFN_DISABLE_TELEMETRY=1'],offline_after_checkpoint_fetch=True),
        origins=dict(development=[720,864,1008],confirmation=[576,1152,1439],final=1728,horizon=289,columns=217),
        inputs=[dict(name=f'{transform}_{context}',transform=transform,context=context,point='median') for context in ['c576','fullprefix'] for transform in ['raw','log1p']],
        features=dict(pipeline='Official default IndexEncoder + DatetimeEncoder + AutoPeriodicEncoder; no custom forecast-feature search.',fit_per_cell=True,training_target='Only own-cell prefix t<origin',future_target='NaN for all289 rows',known_future='timestamp-derived features only',period_selection='FFT uses observed prefix target after dropping future NaNs',cross_cell_truth=False),
        inference=dict(n_estimators=8,random_state=42,batch_size=8,dtype='float32',use_amp=False,use_fa3=False,offload_mode=False,kv_cache=False,strict_deterministic=True,TF32=False,SDPA='MATH',point_inverse='raw max(median,0); log1p float64 expm1(median) then max0; fail overflow; no arbitrary upper clipping',finetune=False),
        matched_control=dict(model='LightGBMRegressor',objective='regression_l1',same_prefix_feature_matrices=True,n_estimators=150,num_leaves=15,learning_rate=.05,min_child_samples=20,reg_lambda=1,num_threads=4,random_state=42,deterministic=True,force_col_wise=True,early_stopping=False,control_may_qualify=True),
        fitting=dict(expert_fits=4*6,feature_control_fits=4*6,calibration_control_fits=6,total=54,
            published='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',target='accuracy_seed_next/runs/objective_blend/equal_average',
            formula='p=(1+cal)*g+w*g/(g+1e6)*(q-g)',weight_bounds=[0,.6],cal_bounds=[-.005,.005],penalty='.001*w^2+.01*cal^2',objective='mean of target-reference five metric ratios over three DEV folds',protected_subsets='all5 and each4',protected_mean_upper=.9999,dual_foldmetric_upper=1.02,ratio_tolerance=1e-8,optimizer='SLSQP zero initial, analytic gradient, maxiter300 ftol1e-11'),
        retention=dict(freeze_max=2,DEV_and_ALL_requirements='Both references: >=4 mean metrics improve, overall mean improves, majority fold means improve, max foldmetric deterioration <=2% with ratio tolerance1e-8.',prefer='Five actual mean improvements over published reference',order='Freeze by DEV; final retain first ALL6-qualified candidate in frozen order, never reorder by CONF score.',one_percent_goal='Eligible candidate must improve original target ALL6 mean >=1% to claim goal.',empty_DEV_freeze='Do not generate/read CONF predictions; stop.'),
        checks=['synthetic feature interface without checkpoint','actual CPU smoke after approval','all289 shape and timestamp mapping','future mutation leaves train/features/predictions unchanged','strict fixed input repeat and fresh weight reload','native point vs canonical metrics','finite nonnegative official CSV with timestamp','same recipe seed1903/2026 sensitivity only if frozen, no seed promotion','source/model/data/frozen SHA binding'],
        resource_plan='No weights/GPU until parent review. Then dedicated venv reads existing torch; do not upgrade shared environments. Measure one unscored synthetic/single-series smoke before finite DEV; no forecast accuracy from smoke is inspected.',
        historical_windows_previously_exposed=True,independent_blind_validation=False,POST_CONF_retuning=False,scope_note='Pretrained external fusion branch, not the from-scratch LSTM route.')
    write(ROOT/'proposal.json',proposal)
    print('PROPOSAL',sha(ROOT/'proposal.json'),'STATIC_AUDIT',sha(ROOT/'interface_static_audit.json'),flush=True)
if __name__=='__main__':main()
