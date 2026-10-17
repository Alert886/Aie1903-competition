"""Independent reconstruction and score audit for the fixed actual-four proposal."""
import csv,hashlib
import numpy as np
import actual_four as a
from audit_difference import compare

def main():
    protocol,frozen=a.guard();R=a.R;P=a.P;c=a.c;data=c.Data()
    conf=a.read(R/'runs/confirmation.json');binding=a.read(R/'runs/confirmation_binding.json')
    assert conf['frozen_sha256']==binding['frozen_sha256']==c.sha(R/'runs/frozen.json')
    assert binding['global_frozen_sha256']==c.sha(P/'structure_round_20261018/global_frozen.json')
    for name,digest in binding['input_sha256'].items():assert c.sha(P/name)==digest
    assert len(conf['candidates'])==1;row=conf['candidates'][0];alpha,cal=protocol['proposal']['coefficients']
    assert 0<=alpha<=.6 and -.005<=cal<=.005 and row['recipe']==protocol['proposal']
    preds={};checks=[]
    for o in c.ALL+[1728]:
        if o in c.DEV:
            path=P/'foundation_difference_20261018/runs/forecasts/logratio_c288'/f'{o}.npy'
            native=P/'foundation_difference_20261018/runs/native/logratio_c288'/f'{o}.npy'
        else:path=R/'runs/forecasts'/f'{o}.npy';native=R/'runs/native'/f'{o}.npy'
        meta=a.read(path.with_suffix('.json'));assert c.sha(path)==meta['sha256'] and c.sha(native)==meta['native_sha256']
        past=np.array(data.values[:o],dtype=np.float64,order='C');delta=np.log1p(past[288:])-np.log1p(past[:-288]);n=min(len(delta),288)//32*32
        inp=np.ascontiguousarray(delta[-n:].T,dtype=np.float32)
        assert hashlib.sha256(inp.tobytes()).hexdigest()==meta['input_sha256']
        raw=np.load(native,allow_pickle=False);q=np.zeros((289,217))
        for h in range(289):
            base=past[o+h-288] if h<288 else q[0]
            q[h]=np.maximum(np.expm1(np.log1p(base)+raw[:,4,h].astype(np.float64)),0)
        saved_q=np.load(path,allow_pickle=False);assert np.allclose(q,saved_q,rtol=1e-13,atol=1e-7)
        g=np.load(a.old.G/f'{o}.npy',allow_pickle=False);rebuilt=g+cal*g+alpha*g/(g+1e6)*(saved_q-g)
        item=row['predictions'][str(o)];assert c.sha(P/item['path'])==item['sha256']
        saved=np.load(P/item['path'],allow_pickle=False);assert np.isfinite(saved).all() and (saved>=0).all()
        assert np.allclose(rebuilt,saved,rtol=1e-12,atol=1e-7);preds[o]=saved
        checks.append(dict(origin=o,native_rebuild_max_error=float(abs(q-saved_q).max()),fusion_rebuild_max_error=float(abs(rebuilt-saved).max())))
    for ref,base in [('target',c.BASE),('published',a.old.G)]:
        for group,origins in [('development',c.DEV),('confirmation',c.CONF),('all',c.ALL)]:compare(preds,origins,base,row[ref][group],data)
    qualified=all(row[ref]['all']['eligible'] for ref in ['target','published']);assert row['qualifies_upgrade']==qualified
    assert row['one_percent_met']==bool(qualified and row['target']['all']['mean_gain_percent']>=1)
    csvpath=P/row['official_csv']['path'];assert c.sha(csvpath)==row['official_csv']['sha256']
    with csvpath.open(encoding='utf-8',newline='') as fp:lines=list(csv.reader(fp))
    assert lines[0]==['timestamp',*data.columns] and len(lines)==290 and all(len(r)==218 for r in lines)
    assert [r[0] for r in lines[1:]]==data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
    assert [r[1:] for r in lines[1:]]==[[format(float(n),'.10f') for n in v] for v in preds[1728]]
    report=dict(passed=True,protocol_sha256=c.sha(R/'protocol.json'),frozen_sha256=c.sha(R/'runs/frozen.json'),source_sha256=c.sha(__file__),
        confirmation_sha256=c.sha(R/'runs/confirmation.json'),checks=checks,qualified=qualified,one_percent_met=row['one_percent_met'],csv_sha256=c.sha(csvpath),shape=[289,218],
        original_optimizer_converged=False,retention_based_on_actual_metrics=True,historical_exploratory=True,independent_blind_validation=False)
    a.write(R/'runs/independent_audit.json',report);print('ACTUAL_FOUR_AUDIT_PASS',qualified,row['published']['all']['mean_gain_percent'])

if __name__=='__main__':main()
