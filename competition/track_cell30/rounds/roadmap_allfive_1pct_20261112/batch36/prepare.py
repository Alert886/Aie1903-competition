import sys,shutil,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch07'))
import visible_training as visible
import signed_teacher as prior
from common import read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    core=HERE.parent/'batch34/repair01/run_remote.py';shutil.copyfile(core,HERE/'lora_core34.py')
    write(HERE/'CORE_REUSE.json',{'source_sha256':sha(core),'copy_sha256':sha(HERE/'lora_core34.py'),
        'reused_only':['risk_terms','auxiliary','Capture','canonicalutilities','LoRAconfig'],'loss_and_optimizer_formula_not_changed':True})
    for o in (861,1150):
        dest=HERE/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        old=HERE.parent/'batch35/inputs'/f'{o}.npz';meta=read(old.with_suffix('.json'));assert sha(old)==meta['input_sha256']
        with np.load(old,allow_pickle=False) as f:arrays={k:f[k].copy() for k in f.files}
        h=arrays['history'];age=np.where(arrays['reference_source_leads']>=0,arrays['reference_source_leads'],np.nan).astype(float)
        cases=[];ys=[];priors=[];ages=[];labels=[];source_hashes={}
        for s,rows in visible.visible_rows(o).items():
            end=s+max(rows)+1;lower=max(s,290+144);upper=end-128
            if upper<lower:continue
            cuts=np.rint(np.linspace(lower,upper,16)).astype(int);assert len(np.unique(cuts))==16
            parent=prior.t.load_base(s);source_hashes[str(s)]=sha(prior.t.CACHE/f'origins/{s}/expected_prediction.npy')
            for cut in cuts:
                ncut=cut-290;length=end-cut;lead=cut-s;assert ncut>=144 and 128<=length<=289 and lead+length<=289 and end<=o
                py=np.full((289,30),np.nan);pp=np.full((289,30),np.nan);pa=np.full(289,np.nan);rl=np.full(289,-1,int)
                py[:length]=h[ncut:ncut+length];pp[:length]=parent[lead:lead+length];pa[:length]=lead+np.arange(length);rl[:length]=np.arange(cut,end)
                refs=arrays['reference_source_origins'][:ncut];assert (refs[refs>=0]<cut).all()
                cases.append([s,cut,end,length]);ys.append(py);priors.append(pp);ages.append(pa);labels.append(rl)
        cases=np.array(cases);labels=np.stack(labels);expected=32 if o==861 else 48;assert len(cases)==expected
        valid=labels>=0;assert labels[valid].max()==o-1 and np.unique(labels[valid]).size==(427 if o==861 else 716)
        packed={'history':h,'historical_source_reference':arrays['historical_source_reference'],'historical_age':age,
            'reference_source_origins':arrays['reference_source_origins'],'timestamps':arrays['timestamps'],'future_timestamps':arrays['future_timestamps'],
            'query_prior':arrays['reference_future'],'cases':cases,'case_y':np.stack(ys),'case_prior':np.stack(priors),'case_age':np.stack(ages),'case_label_rows':labels}
        dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,**packed)
        norms=read(HERE.parent/'batch34/inputs'/f'{o}.json')
        write(dest.with_suffix('.json'),{'origin':o,'input_sha256':sha(dest),'plan_sha256':sha(HERE/'PREDECLARED.json'),
            'core_sha256':sha(HERE/'lora_core34.py'),'max_observation_original':o-1,'current_forecast_truth_present':False,'no_new_sunday_access':True,
            'target_normalizers':norms['target_normalizers'],'aux_normalizers':norms['aux_normalizers'],
            'episode_count':len(cases),'unique_training_target_times':int(np.unique(labels[valid]).size),
            'rolling_target_references_with_repeats':int(valid.sum()),'source_forecasts_sha256':source_hashes,
            'partial_unknown_targets_are_NaN':True,'legacy_prediction_inheritance':True})
    shutil.copyfile(HERE.parent/'batch35/source_reference.json',HERE/'source_reference.json')
    shutil.copyfile(HERE.parent/'batch34/SETUP_TERMINAL.json',HERE/'SETUP_TERMINAL.json')
    print('Prepared32/48 fixedcutprior episodes; actualunique427/716times, missingtargetsNaN, samepastnormalizers.')
if __name__=='__main__':main()
