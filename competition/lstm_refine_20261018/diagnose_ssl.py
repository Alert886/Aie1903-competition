"""DEV-only matched-update attribution for every registered pretraining pair."""
import json
from pathlib import Path
import numpy as np
import reconstruction as r
from cache_complement import DEV,vec,describe
ROOT=Path(__file__).resolve().parent

def main():
    data=r.Data();rows=[]
    for cfg in r.configurations():
        if not cfg.pretrain_steps:continue
        for checkpoint in [100,300,600]:
            compare={key:[] for key in ['same_forecast_steps','same_total_updates']}
            for origin in DEV:
                y=data.values[origin:origin+289]
                p=np.load(ROOT/f'runs/ssl_models/{cfg.name}/42/{origin}/prediction{checkpoint:04}.npy')
                for name,step in [('same_forecast_steps',checkpoint),('same_total_updates',checkpoint+cfg.pretrain_steps)]:
                    control=np.load(ROOT/f'runs/ssl_models/{cfg.head}_supervised/42/{origin}/prediction{step:04}.npy')
                    compare[name].append(vec(y,p)/vec(y,control))
            rows.append({'name':cfg.name,'forecast_steps':checkpoint,'total_updates':checkpoint+cfg.pretrain_steps,
                'comparisons':{key:describe(np.array(value)) for key,value in compare.items()}})
    r.write_json(ROOT/'runs/ssl_dev_attribution.json',rows)
    print(json.dumps([{'name':v['name'],'step':v['forecast_steps'],**{k:round(q['mean_gain_percent'],6) for k,q in v['comparisons'].items()}} for v in rows],indent=2))

if __name__=='__main__':main()
