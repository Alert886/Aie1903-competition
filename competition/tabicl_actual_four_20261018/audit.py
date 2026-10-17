"""Independent metrics and fixed selection; no optimizer calls."""
from pathlib import Path
import sys,json,csv,hashlib
sys.dont_write_bytecode=True
import numpy as np
R=Path(__file__).resolve().parent;P=R.parent;OLD=P/'foundation_tabicl_20261018';sys.path.insert(0,str(OLD));import audit_tabicl as independent
c=independent.c;read=independent.read;sha=independent.sha

def main():
    p=read(R/'protocol.json');f=read(R/'runs/frozen.json');assert f['protocol_sha256']==sha(R/'protocol.json') and f['selected']==[p['proposal']]
    for key in ['sources','inputs']:
        for name,digest in p[key].items():assert sha(P/name)==digest,name
    data=c.Data();assert data.fingerprint==p['data'];eligible=[]
    for row in read(OLD/'runs/development.json')['candidates']:
        x=np.array(row['coefficients']);bounded=bool(np.isfinite(x).all() and 0<=x[0]<=.6 and -.005<=x[1]<=.005)
        if bounded and not row['valid'] and row['target']['eligible'] and row['published']['eligible']:eligible.append(row)
    key=lambda r:(r['published']['metric_wins']!=5,-round(r['target']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['name'])
    eligible.sort(key=key);assert len(eligible)==5 and p['proposal']['name']==eligible[0]['name'] and p['proposal']['coefficients']==eligible[0]['coefficients']
    recipe=p['proposal'];x=np.array(recipe['coefficients']);pred={};errors=[]
    have_conf=(R/'runs/confirmation.json').exists();origins=c.ALL+[1728] if have_conf else c.DEV
    for o in origins:
        g=independent.array(independent.G,o);q=independent.array(OLD/'runs/forecasts/lightgbm_raw_c576',o);meta=read(OLD/'runs/forecasts/lightgbm_raw_c576'/f'{o}.json')
        assert meta['sha256']==sha(OLD/'runs/forecasts/lightgbm_raw_c576'/f'{o}.npy')
        assert meta['protocol_sha256']==sha(OLD/'protocol.json') and meta['source_registration_sha256']==sha(OLD/'source_registration.json')
        assert meta['reload_first_cell_max_error']==0 and meta['future_mutation_all217_features_exact']
        pred[o]=g+x[0]*(g/(g+1e6))*(q-g)+x[1]*g;assert np.isfinite(pred[o]).all() and (pred[o]>=0).all()
        if o in c.DEV:
            saved=np.load(P/recipe['predictions'][str(o)]['path'],allow_pickle=False);assert sha(P/recipe['predictions'][str(o)]['path'])==recipe['predictions'][str(o)]['sha256'];assert np.allclose(saved,pred[o],rtol=1e-12,atol=1e-7);errors.append(float(abs(saved-pred[o]).max()))
    reports={ref:independent.report(pred,c.DEV,base,data,recipe[ref]) for ref,base in [('target',independent.TARGET),('published',independent.G)]};assert all(r['eligible'] for r in reports.values())
    confirmation=None
    if have_conf:
        conf=read(R/'runs/confirmation.json');assert conf['frozen_sha256']==sha(R/'runs/frozen.json') and len(conf['candidates'])==1;row=conf['candidates'][0];assert row['name']==recipe['name']
        binding=read(R/'runs/confirmation_binding.json');assert binding['global_frozen_sha256']==sha(P/'structure_round_20261018/global_frozen.json') and binding['frozen_sha256']==sha(R/'runs/frozen.json')
        for name,digest in binding['input_sha256'].items():assert sha(P/name)==digest
        verification=read(R/'runs/model_verification.json');assert verification['passed'] and verification['CPU_only'] and not verification['CUDA_initialized']
        for o in origins:
            path=P/row['predictions'][str(o)]['path'];assert sha(path)==row['predictions'][str(o)]['sha256'];saved=np.load(path,allow_pickle=False);assert np.allclose(saved,pred[o],rtol=1e-12,atol=1e-7);pred[o]=saved
        confirmation={ref:{group:independent.report(pred,oo,base,data,row[ref][group]) for group,oo in [('development',c.DEV),('confirmation',c.CONF),('all',c.ALL)]} for ref,base in [('target',independent.TARGET),('published',independent.G)]}
        qualified=all(z['all']['eligible'] for z in confirmation.values());assert row['qualifies_upgrade']==qualified and row['one_percent_met']==bool(qualified and confirmation['target']['all']['mean_gain_percent']>=1)
        path=P/row['official_csv']['path'];assert sha(path)==row['official_csv']['sha256']
        with path.open(encoding='utf-8',newline='') as stream:lines=list(csv.reader(stream))
        assert len(lines)==290 and lines[0]==['timestamp',*data.columns] and all(len(v)==218 for v in lines)
        assert [v[0] for v in lines[1:]]==data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
        assert [v[1:] for v in lines[1:]]==[[format(float(n),'.10f') for n in v] for v in pred[1728]]
    c.write_json(R/'runs'/('independent_audit.json' if have_conf else 'development_audit.json'),dict(passed=True,protocol_sha256=sha(R/'protocol.json'),frozen_sha256=sha(R/'runs/frozen.json'),source_sha256=sha(__file__),chosen=recipe['name'],selection_recomputed=True,existing_proposal_pool=len(eligible),development=reports,confirmation=confirmation,maximum_DEV_rebuild_error=max(errors),no_new_fits=True,post_DEV_exploration=True,independent_blind_validation=False))
    print('FIXED_PROPOSAL_AUDIT_PASS',recipe['name'],have_conf)

if __name__=='__main__':main()
