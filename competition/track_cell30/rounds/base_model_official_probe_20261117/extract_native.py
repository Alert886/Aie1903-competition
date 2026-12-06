"""Extract native medians from existing Cell30 models. Never parse labels."""
from pathlib import Path
import io,csv,json,hashlib,os
import numpy as np
import paramiko

ROOT=Path("Z:/Allen's document/大二/AIE1903/数据竞赛")
OUT=ROOT/'track_cell30/rounds/base_model_official_probe_20261117'
OUT.mkdir(exist_ok=True)
(OUT/'inputs').mkdir(exist_ok=True)
(OUT/'sources').mkdir(exist_ok=True)
(OUT/'exports').mkdir(exist_ok=True)
BASE='/ai/aie1903/work/cell30_full_chain_refit_20261106/adapted_core/competition'
R48=BASE+'/round48_cell30_causal_state_20261104/gpu/foundation'
R64=BASE+'/round64_cell30_toto2_t0beta_families_20261104/gpu/foundation'
SUB='/ai/aie1903/work/cell30_substantial_release_20261106/origins/1728'
SPECS=[
 ('CHRONOS2_LOGJOINT_FT_Q50','Chronos-2','log-joint, substantial fine-tuned, stored two-seed output',.65,.16,SUB+'/log_joint_quantiles.npy',None),
 ('T0BETA_LOG_Q50','T0-beta','log, native pretrained forecast',.14,.05,R64+'/t0beta/log/1728/quantiles.npy',R64+'/t0beta/log/1728/complete.json'),
 ('T0GAMMA_RAW_Q50','T0-gamma','raw, native pretrained forecast',.08,.04,R48+'/t0gamma/raw/1728/quantiles.npy',R48+'/t0gamma/raw/1728/complete.json'),
 ('TIMESTRAL_RAW_Q50','Timestral','raw, native pretrained forecast',.06,.03,R48+'/timestral/raw/1728/quantiles.npy',R48+'/timestral/raw/1728/complete.json'),
 ('TIMESFM_RAW_Q50','TimesFM','raw, native pretrained forecast',.04,.02,R48+'/timesfm/raw/1728/quantiles.npy',R48+'/timesfm/raw/1728/complete.json'),
 ('TOTO1B_LOGJOINT_Q50','Toto-1B','log-joint, native pretrained forecast',.03,.03,R64+'/toto1b/log_joint/1728/quantiles.npy',R64+'/toto1b/log_joint/1728/complete.json'),
]
plan={'track':'cell30','origin':1728,'selection':'Six deployed distribution-layer families; choose highest representation weight within family. Ties use log for T0-beta, raw for T0-gamma/Timestral/TimesFM. No official or validation score used to select representation or quantile.',
      'point_rule':'Existing native exact q=0.50, no interpolation, clipping, mixture, calibration or scaling; cached multi-seed Chronos is identified explicitly.',
      'weights_scope':'prepare_causal_dataset.py w_q hybrid arithmetic/geometric distribution pool; these are not end-to-end global final-forecast weights.',
      'data_boundary':'Read forecast arrays, provenance JSON and prefix header only; no training/test/Sunday labels parsed.',
      'automatic_submission':False,'new_training':False,'models':[{'id':s[0],'family':s[1],'family_layer_weight':s[3],'representation_layer_weight':s[4]} for s in SPECS]}
(OUT/'PLAN.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf8')
ref=ROOT/'track_cell30/rounds/uniform_official_20261115/inputs/official_reference.json'
schema=json.loads(ref.read_text());columns=schema['columns'];times=schema['timestamps']
assert len(columns)==31 and len(times)==289 and len(set(times))==289
client=paramiko.SSHClient();client.load_system_host_keys();client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('10.27.126.1',port=36408,username='root',password=os.environ['AIE_SSH_PASS'],timeout=15,allow_agent=False,look_for_keys=False)
bank={};models=[]
try:
 with client.open_sftp() as sftp:
  def blob(path):
   with sftp.open(path,'rb') as f:return f.read()
  for path in ['/root/cell30_opt_20261114/build_cache.py','/root/cell30_opt_20261114/prepare_causal_dataset.py']:
   (OUT/'sources'/Path(path).name).write_bytes(blob(path))
  # Header only; never read observed label rows.
  prefix=BASE+'/round48_cell30_causal_state_20261104/prefix_1728.csv'
  with sftp.open(prefix,'r') as f:header=f.readline()
  if isinstance(header,bytes):header=header.decode('utf8')
  assert next(csv.reader([header]))==columns
  for sid,family,variant,fw,rw,path,mp in SPECS:
   raw=blob(path);q=np.load(io.BytesIO(raw),allow_pickle=False)
   assert q.ndim==3 and q.shape[1:]==(289,30) and np.isfinite(q).all() and (q>=0).all()
   assert (np.diff(q,axis=0)>=-1e-7).all()
   if mp:
    meta=json.loads(blob(mp));levels=np.array(meta['levels'],float)
    assert meta['origin']==1728 and meta['max_observation']==1727
    (OUT/'sources'/f'{sid}_complete.json').write_text(json.dumps(meta,indent=2))
    cutoff=[meta['max_observation']]
   else:
    levels=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])
    cutoff=[];prov=[]
    for seed in [42,1903]:
     name=f'log_joint_s{seed}_provenance.json';m=json.loads(blob(SUB+'/'+name));prov.append(m)
     (OUT/'sources'/name).write_text(json.dumps(m,indent=2))
     print('Chronos provenance',json.dumps(m)[:1800],flush=True)
     # Inspect actual provenance schema before finalizing cutoff verification.
    meta={'seed_provenance':prov}
   assert len(levels)==len(q)
   indices=np.flatnonzero(np.isclose(levels,.5,rtol=0,atol=1e-12));assert len(indices)==1
   p=q[int(indices[0])].astype(float)
   bank[sid]=p
   np.save(OUT/'inputs'/f'{sid}_native_quantiles.npy',q)
   filename=f'cell30_BASE_{sid}_1728_20261117.csv'
   row={'id':sid,'family':family,'variant':variant,'family_layer_weight':fw,'representation_layer_weight':rw,'filename':filename,
        'remote_source':path,'source_sha256':hashlib.sha256(raw).hexdigest(),'levels':levels.tolist(),'selected_quantile':.5,'selected_index':int(indices[0]),
        'shape':list(p.shape),'minimum':float(p.min()),'maximum':float(p.max()),'source_metadata':meta,'cutoffs':cutoff}
   models.append(row);print(sid,'shape',p.shape,'range',row['minimum'],row['maximum'],flush=True)
finally:client.close()
np.savez_compressed(OUT/'inputs/formal_predictions.npz',**bank)
payload={'columns':columns,'timestamps':times,'models':[{'id':r['id'],'filename':r['filename'],'values':bank[r['id']].tolist()} for r in models]}
(OUT/'exports/payload.json').write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
manifest={'plan':plan,'models':models,'template_source':str(ref),'columns':columns,'timestamps':times}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print('Prepared',len(models),'Cell30 native q50 exports')
