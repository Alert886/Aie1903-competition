"""Independent bounded signed formula, score, selection and CSV audit."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;S=P/'signed_sundial_20261018'
sys.path.insert(0,str(P/'refinement_20261018'))
from audit_fusion import sha,read,metric
DEV=[720,864,1008];CONF=[576,1152,1439];ALL=sorted(DEV+CONF)

def main():
    protocol=read(S/'protocol.json');reg=read(S/'source_registration.json');frozen=read(S/'runs/frozen.json');dev=read(S/'runs/development.json')
    assert reg['protocol_sha256']==sha(S/'protocol.json')==frozen['protocol_sha256']
    assert frozen['source_registration_sha256']==sha(S/'source_registration.json')
    assert frozen['development_sha256']==sha(S/'runs/development.json')
    for field in [protocol['source_sha256'],protocol['development_input_sha256'],reg['source_sha256']]:
        for name,h in field.items():assert sha(P/name)==h,name
    data=P/'lstm_scratch/data'
    if not (data/'cell_217_train.csv').exists():data=P/'forecast/data'
    assert sha(data/'cell_217_train.csv')==protocol['data']['train_sha256']
    y=pd.read_csv(data/'cell_217_train.csv').iloc[:,1:].to_numpy(dtype=float)
    refs={'target':P/'accuracy_seed_next/runs/objective_blend/equal_average','published':P/'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'}
    def expert(name,o):
        src=P/'foundation_sundial_20261018' if o in DEV else S
        file=src/'runs/forecasts'/name/f'{o}.npy';m=read(file.with_suffix('.json'))
        assert sha(file)==m['sha256'] and m['protocol_sha256']==sha(src/'protocol.json')
        a=np.load(file,allow_pickle=False)
        assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
        return a
    def predict(row,o):
        g=np.load(refs['published']/f'{o}.npy');coef=row['coefficients']
        assert abs(coef[-1])<=.005+1e-12
        result=g*(1+coef[-1])
        if not row['control']:
            assert abs(coef[0])<=.6+1e-12
            q=expert(row['structure'],o)
            result+=coef[0]*np.clip(g/(g+1e6)*(q-g),-.5*g,.5*g)
        assert (result>=.695*g-1e-8).all() and (result<=1.305*g+1e-8).all()
        return result
    def check_report(pred,origins,key,saved):
        rr=np.array([metric(y[o:o+289],pred[o])/metric(y[o:o+289],np.load(refs[key]/f'{o}.npy')) for o in origins])
        assert np.allclose(rr,[r['ratios'] for r in saved['folds']],rtol=1e-12,atol=0)
        wins=int((rr.mean(0)<1-1e-8).sum());folds=int((rr.mean(1)<1-1e-8).sum())
        eligible=bool(wins>=4 and folds>len(origins)/2 and rr.mean()<1-1e-8 and rr.max()<=1.02+1e-8)
        assert eligible==saved['eligible'] and wins==saved['metric_wins'] and folds==saved['fold_wins']
        assert abs(float(100*(1-rr.mean()))-saved['mean_gain_percent'])<1e-9
        return rr
    checks=[];eligible=[]
    assert len(dev['candidates'])==48 and len(dev['controls'])==6
    for row in dev['candidates']+dev['controls']:
        pred={}
        for o in DEV:
            info=row['predictions'][str(o)];assert sha(P/info['path'])==info['sha256']
            actual=np.load(P/info['path']);assert np.allclose(actual,predict(row,o),rtol=1e-13,atol=1e-8)
            pred[o]=actual
        ratios={key:check_report(pred,DEV,key,row[key]) for key in refs}
        protected=[j for j in range(5) if j!=row['excluded']]
        slack=min((1.02-ratios['target']).min(),(1.02-ratios['published']).min(),(.9999-ratios['published'].mean(0)[protected]).min())
        assert abs(slack-row['minimum_slack'])<1e-11
        valid=bool(row['optimizer_success'] and slack>=-1e-8);assert valid==row['valid']
        ok=bool(not row['control'] and valid and row['target']['eligible'] and row['published']['eligible'])
        assert ok==row['eligible_for_freeze']
        if ok:eligible.append(row)
        checks.append(dict(name=row['name'],eligible=ok,published_gain=row['published']['mean_gain_percent']))
    key=lambda r:(-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name'])
    chosen=sorted([r for r in eligible if r['published']['preferred']],key=key)[:1]
    for row in sorted(eligible,key=key):
        if not any(all(np.allclose(np.load(P/row['predictions'][str(o)]['path']),np.load(P/r['predictions'][str(o)]['path']),rtol=1e-10,atol=1e-6) for o in DEV) for r in chosen):chosen.append(row)
        if len(chosen)==2:break
    assert [r['name'] for r in chosen]==[r['name'] for r in frozen['selected']]
    confirmed=[];recommendation=None;one_percent=False
    if (S/'runs/confirmation.json').exists():
        cr=read(S/'runs/confirmation.json');assert cr['frozen_sha256']==sha(S/'runs/frozen.json')
        for path,h in read(S/'runs/confirmation_binding.json')['input_sha256'].items():assert sha(P/path)==h,path
        assert [r['name'] for r in cr['candidates']]==[r['name'] for r in chosen]
        for row in cr['candidates']:
            pred={}
            for o in ALL+[1728]:
                info=row['predictions'][str(o)];assert sha(P/info['path'])==info['sha256']
                pred[o]=np.load(P/info['path']);assert np.allclose(pred[o],predict(row['recipe'],o),rtol=1e-13,atol=1e-8)
            for ref in refs:
                for group,origins in [('development',DEV),('confirmation',CONF),('all',ALL)]:check_report(pred,origins,ref,row[ref][group])
            ok=bool(row['target']['all']['eligible'] and row['published']['all']['eligible'])
            assert ok==row['qualifies_upgrade']
            assert row['one_percent_met']==bool(ok and row['target']['all']['mean_gain_percent']>=1)
            csv=P/row['official_csv']['path'];assert sha(csv)==row['official_csv']['sha256']
            frame=pd.read_csv(csv);template=pd.read_csv(data/'cell_217_test.csv')
            assert frame.shape==(289,218) and list(frame.columns)==list(template.columns)
            assert frame.iloc[:,0].tolist()==template.iloc[:,0].tolist()
            assert np.allclose(frame.iloc[:,1:].to_numpy(),pred[1728],rtol=0,atol=1e-7)
            if ok and recommendation is None:recommendation=row['name'];one_percent=row['one_percent_met']
            confirmed.append(dict(name=row['name'],qualifies=ok,one_percent_met=row['one_percent_met'],
                target_gain=row['target']['all']['mean_gain_percent'],published_gain=row['published']['all']['mean_gain_percent']))
    result=dict(passed=True,source_sha256=sha(Path(__file__)),protocol_sha256=sha(S/'protocol.json'),
        frozen_sha256=sha(S/'runs/frozen.json'),development=checks,confirmation=confirmed,
        selected=[r['name'] for r in chosen],recommended_candidate=recommendation,one_percent_met=one_percent,
        historical_exploratory=True,independent_blind_validation=False)
    (ROOT/'signed_independent_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('PARENT_SIGNED_AUDIT_PASS',len(checks),len(confirmed),recommendation,one_percent)

if __name__=='__main__':main()
