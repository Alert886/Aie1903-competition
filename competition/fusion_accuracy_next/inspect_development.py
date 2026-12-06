"""Summarize fixed DEV feature comparisons; never accesses confirmation targets."""
import numpy as np
import lightgbm as lgb
import accuracy_run as a

def main():
    frozen=a.b.read(a.ROOT/'runs/frozen.json');names=a.b.read(a.ROOT/'feature_names.json');result={}
    for recipe in frozen['selected']:
        gains=[];standalone={}
        for origin in a.b.DEV:
            path=a.expert_dir(recipe['config'],origin,42)/'model.txt'
            model=lgb.Booster(model_str=path.read_text(encoding='utf8'))
            values=model.feature_importance(importance_type='gain',iteration=recipe['config']['step'])
            gains.append(values/max(values.sum(),1e-15))
            standalone[origin]=np.load(a.expert_path(recipe['config'],origin))
        values=np.mean(gains,axis=0)
        result[recipe['name']]={'top15_training_gain':[{'feature':names[str(i)],'gain_fraction':float(values[i])} for i in np.argsort(-values)[:15]],
            'importance_is_causal':False,'importance_note':'Tree split gain is descriptive; correlated inputs can exchange importance. Matched held-out DEV feature-family comparison is separate.',
            'standalone_expert':a.mean.report(standalone,a.b.DEV)}
    rows=a.b.read(a.ROOT/'runs/screen.json')
    comparison={family:[{'name':r['name'],'current_gain_percent':r['current']['mean_gain_percent'],'five_mean':r['preferred_five_mean']} for r in rows if r['config']['family']==family] for family in a.FAMILIES}
    a.b.write(a.ROOT/'runs/development_diagnostics.json',{'experts':result,'family_comparison':comparison})
    for name,row in result.items():print(name,'top_features',[x['feature'] for x in row['top15_training_gain'][:5]],flush=True)

if __name__=='__main__':main()
