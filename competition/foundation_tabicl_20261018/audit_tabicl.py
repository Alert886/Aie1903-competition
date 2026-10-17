"""Independent NumPy arithmetic, metrics, DEV selector and final CSV audit.

Never calls the optimizer or fit_tabicl's prediction/report/selection helpers.
"""
from pathlib import Path
import sys,json,csv,argparse,hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'innovation_20261018'));import common as c
import numpy as np
METRICS=['MAE','RMSE','MAPE','M3','M6'];TOL=1e-8
G=P/'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'
TARGET=P/'accuracy_seed_next/runs/objective_blend/equal_average'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def array(folder,o):return np.load(folder/f'{o}.npy',allow_pickle=False)
def own_metrics(y,p):
    assert y.shape==p.shape and np.isfinite(y).all() and (y>0).all() and np.isfinite(p).all()
    absolute=np.abs(y-p);percentage=100*absolute/y
    return np.array([absolute.mean(),np.sqrt(np.square(y-p).mean()),percentage.mean(),percentage[y>=300000].mean(),percentage[y>=1000000].mean()])
def report(pred,origins,base,data,saved=None):
    ratios=np.array([own_metrics(data.values[o:o+289],pred[o])/own_metrics(data.values[o:o+289],array(base,o)) for o in origins])
    means=ratios.mean(0);wins=int((means<1-TOL).sum());foldwins=int((ratios.mean(1)<1-TOL).sum())
    eligible=bool(wins>=4 and foldwins>len(origins)/2 and ratios.mean()<1-TOL and ratios.max()<=1.02+TOL)
    out=dict(mean_gain_percent=float(100*(1-ratios.mean())),metric_gain_percent={m:float(100*(1-v)) for m,v in zip(METRICS,means)},metric_wins=wins,fold_wins=foldwins,
        worst_single_deterioration_percent=float(max(0,100*(ratios.max()-1))),eligible=eligible,preferred=bool(eligible and wins==5),ratios=ratios.tolist(),fold_mean_gain_percent={str(o):float(100*(1-row.mean())) for o,row in zip(origins,ratios)})
    if saved is not None:
        for key in ['metric_wins','fold_wins','eligible','preferred']:assert saved[key]==out[key],(key,saved[key],out[key])
        for key in ['mean_gain_percent','worst_single_deterioration_percent']:assert abs(saved[key]-out[key])<1e-10,(key,saved[key],out[key])
        assert np.allclose([saved['metric_gain_percent'][m] for m in METRICS],list(out['metric_gain_percent'].values()),rtol=0,atol=1e-10)
        assert [x['origin'] for x in saved['folds']]==origins
        assert np.allclose([x['ratios'] for x in saved['folds']],ratios,rtol=0,atol=2e-13)
        for o,row in zip(origins,saved['folds']):
            assert np.allclose([row['metrics'][m] for m in METRICS],own_metrics(data.values[o:o+289],pred[o]),rtol=1e-12,atol=1e-10)
    return out
def formula(recipe,o):
    g=array(G,o);x=recipe['coefficients']
    if recipe['control']:return g+x[0]*g
    q=array(ROOT/'runs/forecasts'/recipe['structure'],o)
    return g+x[0]*(g/(g+1e6))*(q-g)+x[1]*g
def native_check(structure,o,protocol_sha,registration_sha):
    path=ROOT/'runs/forecasts'/structure/f'{o}.npy';meta=read(path.with_suffix('.json'));q=np.load(path,allow_pickle=False)
    assert meta['sha256']==sha(path) and meta['protocol_sha256']==protocol_sha and meta['source_registration_sha256']==registration_sha
    assert q.shape==(289,217) and np.isfinite(q).all() and (q>=0).all()
    assert meta['reload_first_cell_max_error']==0 and meta['future_mutation_all217_features_exact'] is True
    assert len(meta['feature_sha256'])==217 and meta['seed']==42 and meta['origin']==o
    family,config=structure.split('_',1)
    assert meta['family']==family and meta['config']['name']==config and meta['config']['point']=='median'
    return dict(structure=structure,origin=o,path=path.relative_to(P).as_posix(),sha256=sha(path),metadata_sha256=sha(path.with_suffix('.json')),shape=list(q.shape),feature_sha256=meta['feature_sha256'],family=meta['family'])
def self_test():
    y=np.array([100000.,300000.,999999.,1000000.,2000000.]);pred=y*np.array([.9,1.1,.8,1.2,.95]);v=own_metrics(y,pred)
    assert np.allclose(v,[c.metrics(y,pred)[m] for m in METRICS],rtol=1e-13,atol=1e-10)
    g=np.array([0.,1.,1e5,1e6,1e7]);q=np.array([1e7,0.,1e8,3.,1e9])
    for w in [0.,.6]:
        for cal in [-.005,.005]:assert np.all(g+w*g/(g+1e6)*(q-g)+cal*g>=.395*g-1e-8)
    c.write_json(ROOT/'runs/audit_self_test.json',dict(passed=True,synthetic_only=True,no_competition_scores_read=True,canonical_metrics_agree=True,nonnegative_formula_bound=True,source_sha256=sha(__file__)))
    print('INDEPENDENT_AUDIT_SELF_TEST_PASS')
def main():
    p=read(ROOT/'protocol.json');reg=read(ROOT/'source_registration.json');assert reg['protocol_sha256']==sha(ROOT/'protocol.json')
    for path,digest in reg['source_sha256'].items():assert sha(P/path)==digest,path
    cpu=read(ROOT/'runs/cpu_smoke.json');assert cpu['passed'] and cpu['protocol_sha256']==sha(ROOT/'protocol.json') and cpu['source_registration_sha256']==sha(ROOT/'source_registration.json')
    data=c.Data();assert data.fingerprint==p['data'];frozen=read(ROOT/'runs/frozen.json');dev=read(ROOT/'runs/development.json')
    for key,path in [('protocol_sha256','protocol.json'),('source_registration_sha256','source_registration.json'),('development_sha256','runs/development.json'),('verification_sha256','runs/verification.json')]:assert frozen[key]==sha(ROOT/path)
    assert len(dev['candidates'])==48 and len(dev['controls'])==6;assert len(p['structures'])==8
    natives=[native_check(s,o,sha(ROOT/'protocol.json'),sha(ROOT/'source_registration.json')) for s in p['structures'] for o in c.DEV]
    bykey={(r['structure'],r['origin']):r for r in natives}
    for cfg in p['inputs']:
        for o in c.DEV:assert bykey[('tabicl_'+cfg['name'],o)]['feature_sha256']==bykey[('lightgbm_'+cfg['name'],o)]['feature_sha256']
    checks=[];eligible=[];native_reports=[]
    for row in dev['candidates']+dev['controls']:
        pred={};errors=[]
        for o in c.DEV:
            e=row['predictions'][str(o)];path=P/e['path'];assert sha(path)==e['sha256'];saved=np.load(path,allow_pickle=False);rebuilt=formula(row,o)
            assert np.allclose(saved,rebuilt,rtol=1e-12,atol=1e-7);assert np.isfinite(saved).all() and (saved>=0).all();pred[o]=saved;errors.append(float(abs(saved-rebuilt).max()))
        reports={key:report(pred,c.DEV,base,data,row[key]) for key,base in [('target',TARGET),('published',G)]};ratios={k:np.array(v['ratios']) for k,v in reports.items()};protected=[i for i in range(5) if i!=row['excluded']]
        slack=min((1.02-ratios['target']).min(),(1.02-ratios['published']).min(),(.9999-ratios['published'].mean(0)[protected]).min())
        assert abs(slack-row['minimum_slack'])<1e-12
        x=row['coefficients'];assert -.005-TOL<=x[-1]<=.005+TOL
        if not row['control']:
            assert 0-TOL<=x[0]<=.6+TOL
            assert row['family']==row['structure'].split('_',1)[0] and row['matched_feature_control']==row['structure'].startswith('lightgbm_')
        valid=bool(row['optimizer_success'] and slack>=-TOL);qualifies=bool(not row['control'] and valid and reports['target']['eligible'] and reports['published']['eligible'])
        assert row['valid']==valid and row['eligible_for_freeze']==qualifies
        if qualifies:eligible.append(row)
        checks.append(dict(name=row['name'],maximum_rebuild_error=max(errors),valid=valid,eligible=qualifies,minimum_slack=float(slack),reports=reports))
    ranking=lambda row:(-round(row['target']['mean_gain_percent'],7),sum(v*v for v in row['coefficients']),row['name'])
    chosen=sorted([r for r in eligible if r['published']['preferred']],key=ranking)[:1]
    for row in sorted(eligible,key=ranking):
        duplicate=any(all(np.allclose(np.load(P/row['predictions'][str(o)]['path'],allow_pickle=False),np.load(P/existing['predictions'][str(o)]['path'],allow_pickle=False),rtol=1e-10,atol=1e-6) for o in c.DEV) for existing in chosen)
        if not duplicate:chosen.append(row)
        if len(chosen)==2:break
    assert [r['name'] for r in chosen]==[r['name'] for r in frozen['selected']]
    for s in p['structures']:
        pred={o:array(ROOT/'runs/forecasts'/s,o) for o in c.DEV};native_reports.append(dict(name=s,family=s.split('_',1)[0],target=report(pred,c.DEV,TARGET,data),published=report(pred,c.DEV,G,data)))
    confirmation=[];retained=None
    if not chosen:
        assert not (ROOT/'runs/confirmation.json').exists()
        assert all(int(x.stem) in c.DEV for x in (ROOT/'runs/forecasts').glob('*/*.npy'))
    elif (ROOT/'runs/confirmation.json').exists():
        conf=read(ROOT/'runs/confirmation.json');assert conf['frozen_sha256']==sha(ROOT/'runs/frozen.json');binding=read(ROOT/'runs/confirmation_binding.json');assert binding['frozen_sha256']==sha(ROOT/'runs/frozen.json')
        for path,digest in binding['input_sha256'].items():assert sha(P/path)==digest,path
        assert [r['name'] for r in conf['candidates']]==[r['name'] for r in chosen]
        for row in conf['candidates']:
            pred={};errors=[]
            for o in c.ALL+[1728]:
                native_check(row['recipe']['structure'],o,sha(ROOT/'protocol.json'),sha(ROOT/'source_registration.json'))
                e=row['predictions'][str(o)];assert sha(P/e['path'])==e['sha256'];saved=np.load(P/e['path'],allow_pickle=False);rebuilt=formula(row['recipe'],o)
                assert np.allclose(saved,rebuilt,rtol=1e-12,atol=1e-7);assert (saved>=0).all() and np.isfinite(saved).all();pred[o]=saved;errors.append(float(abs(saved-rebuilt).max()))
            reports={ref:{group:report(pred,origins,base,data,row[ref][group]) for group,origins in [('development',c.DEV),('confirmation',c.CONF),('all',c.ALL)]} for ref,base in [('target',TARGET),('published',G)]}
            qualifies=bool(reports['target']['all']['eligible'] and reports['published']['all']['eligible']);assert row['qualifies_upgrade']==qualifies
            assert row['one_percent_met']==bool(qualifies and reports['target']['all']['mean_gain_percent']>=1)
            if retained is None and qualifies:retained=row['name']
            path=P/row['official_csv']['path'];assert sha(path)==row['official_csv']['sha256']
            with path.open(encoding='utf-8',newline='') as stream:lines=list(csv.reader(stream))
            assert len(lines)==290 and lines[0]==['timestamp',*data.columns] and all(len(v)==218 for v in lines)
            assert [v[0] for v in lines[1:]]==data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
            assert [v[1:] for v in lines[1:]]==[[format(float(n),'.10f') for n in v] for v in pred[1728]]
            confirmation.append(dict(name=row['name'],reports=reports,maximum_rebuild_error=max(errors),qualifies_upgrade=qualifies,official_csv_sha256=sha(path),official_shape=[289,218]))
    pending=bool(chosen and not confirmation)
    out=dict(passed=True,confirmation_pending=pending,source_sha256=sha(__file__),protocol_sha256=sha(ROOT/'protocol.json'),registration_sha256=sha(ROOT/'source_registration.json'),frozen_sha256=sha(ROOT/'runs/frozen.json'),native_inputs=natives,native_reports=native_reports,all54_development=checks,selected=[r['name'] for r in chosen],confirmation=confirmation,retained_candidate=retained,matched_feature_tables_exact=True,historical_windows_previously_exposed=True,independent_blind_validation=False)
    c.write_json(ROOT/'runs'/('development_audit.json' if pending else 'independent_audit.json'),out);print('INDEPENDENT_TABICL_AUDIT_PASS',len(checks),len(confirmation))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');args=parser.parse_args();self_test() if args.self_test else main()
