import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from research.common import ROOT,Data,read_json,write_json,sha,metrics,decision
from research.model import Config
from step_experiment import OUT,get_configs,train_steps,predpath,CappedBudget,references

def main():
    plan=read_json(ROOT/'mechanism_audit_plan.json');data=Data();out=ROOT/'runs/mechanism';out.mkdir(exist_ok=True)
    frozen_sha=sha(OUT/'frozen.json');candidate_sha=sha(ROOT/'runs/final/enhanced_frozen_candidate.csv')
    write_json(out/'registration.json',{'plan_sha256':sha(ROOT/'mechanism_audit_plan.json'),'code_sha256':sha(__file__),
        'already_frozen_sha256':frozen_sha,'already_created_candidate_sha256':candidate_sha,'timestamp':time.time()})
    start=time.monotonic()
    with CappedBudget('verify') as budget:
        for cfg in get_configs():
            if cfg.name not in plan['configurations']:continue
            for seed in plan['seeds']:
                if time.monotonic()-start>600:raise TimeoutError('Mechanism audit 10-minute cap')
                train_steps(data,Config(**{**cfg.to_dict(),'seed':seed}),1439,plan['updates'],budget)
    truth=data.values[1439:1728];ref=metrics(truth,references(data,[1439])[1439]);rows=[];matched=[]
    for name in plan['configurations']:
        cfg=next(c for c in get_configs() if c.name==name)
        for steps in plan['updates']:
            p=np.mean([np.load(predpath(Config(**{**cfg.to_dict(),'seed':seed}),1439,steps)) for seed in plan['seeds']],axis=0)
            score=metrics(truth,p);low=truth<1e5
            rows.append({'config':name,'updates':steps,**score,'relative_mean':decision(score,ref)['relative_mean'],
                'low_flow_MAPE':float(100*np.mean(np.abs(p[low]-truth[low])/truth[low]))})
            np.save(out/f'{name}_{steps}.npy',p)
        if name=='log_q40':indices=[0,1,2];steps=652
        else:indices=[3,4,5];steps=978
        old=Path('/root/aie1903_lstm_round4_20261012/runs/main/final_models/1439')
        previous=np.mean([np.load(old/str(i)/'prediction.npy') for i in indices],axis=0)
        current=np.load(out/f'{name}_{steps}.npy')
        matched.append({'config':name,'old_updates':steps,'max_absolute_difference':float(np.abs(current-previous).max()),
            'exact':bool(np.array_equal(current,previous))})
    assert sha(OUT/'frozen.json')==frozen_sha and sha(ROOT/'runs/final/enhanced_frozen_candidate.csv')==candidate_sha
    pd.DataFrame(rows).to_csv(out/'controlled_comparison.csv',index=False)
    write_json(out/'verification.json',{'prior_branch_reproduction':matched,'frozen_and_candidate_unchanged':True,'no_reselection':True})
    print(pd.DataFrame(rows).to_string(index=False),flush=True);print(matched,flush=True)

if __name__=='__main__':main()
