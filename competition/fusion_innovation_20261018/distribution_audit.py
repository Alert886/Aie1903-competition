"""Independent distribution/risk checks and deterministic checkpoint reconstruction."""
import numpy as np
import lightgbm as lgb
from scipy.optimize import minimize
import distribution_run as d
c=d.c

def synthetic_risk_check():
    moments=np.zeros((3,4,d.BINS));positions=[80,100,150,180];weights=np.array([.2,.3,.3,.2])
    raw=np.array([[1e5,2e5,5e5,1.5e6]]);norm=dict(MAE=3e5,RMSE=5e5,MAPE=40.,M3=30.,M6=25.)
    support=[]
    for k in positions:support.append(np.exp(.5*(d.EDGES[k-1]+d.EDGES[k])))
    for j in range(4):
        for k,w,rho in zip(positions,weights,support):moments[:,j,k]=[w,w*rho,w*rho*rho]
    predictions,diag=d.decode(raw,moments,norm)
    y=(raw.ravel()[:,None]+1)*np.array(support)-1
    pi3=np.mean(np.sum(weights*(y>=3e5),1));pi6=np.mean(np.sum(weights*(y>=1e6),1))
    coefficient=1/norm['MAE']+100/(y*norm['MAPE'])+100*(y>=3e5)/(y*pi3*norm['M3'])+100*(y>=1e6)/(y*pi6*norm['M6'])
    def risk(a):
        error=a[:,None]*1e6-y
        return np.mean(np.sum(weights*coefficient*abs(error),1))+np.sqrt(np.mean(np.sum(weights*error*error,1)))/norm['RMSE']
    original=risk(predictions['five_risk'].ravel()/1e6)
    optimum=minimize(risk,predictions['five_risk'].ravel()/1e6,method='Powell',options={'xtol':1e-10,'ftol':1e-12})
    assert abs(original-optimum.fun)<1e-7
    assert abs(pi3-diag['predicted_M3_event_probability'])<1e-12 and abs(pi6-diag['predicted_M6_event_probability'])<1e-12
    return dict(independent_Powell_risk=float(optimum.fun),implemented_risk=float(original),absolute_gap=float(abs(original-optimum.fun)),predicted_events_match=True)

def main():
    d.guard();frozen=c.read(d.ROOT/'runs/frozen.json');rows=c.read(d.ROOT/'runs/screen.json');assert len(rows)==18
    assert frozen['screen_sha256']==c.sha(d.ROOT/'runs/screen.json')
    data=c.Data();models=[]
    subset=np.linspace(0,289*217-1,128).astype(int)
    for cfg in d.configs():
        for o in c.DEV:
            path=d.folder(cfg,o);info=c.read(path/'complete.json')
            assert info['source_sha256']==d.hashes()
            assert c.sha(path/'model.txt')==info['model_sha256'] and c.sha(path/'leaf_stats.npz')==info['leaf_statistics_sha256']
            model=lgb.Booster(model_str=(path/'model.txt').read_text(encoding='utf-8'))
            with np.load(path/'leaf_stats.npz',allow_pickle=False) as z:stats=z['statistics']
            query=d.old.extra(np.ascontiguousarray(data.values[:o]),o).reshape(289*217,-1)[subset]
            moments=d.distribution(model,stats,query);prob=moments[0]
            rho=np.divide(moments[1],prob,out=np.zeros_like(prob),where=prob>0)
            y=np.maximum((d.old.raw(o).ravel()[subset,None]+1)*rho-1,1)
            index=np.argmax(np.cumsum(prob,1)>=.5,axis=1)
            median=y[np.arange(len(subset)),index]
            stored=np.load(path/'median.npy',allow_pickle=False).ravel()[subset]
            np.testing.assert_allclose(median,stored,rtol=0,atol=1e-8)
            assert info['last_training_label']<o
            models.append(dict(config=cfg['name'],origin=o,checkpoint_hashes_verified=True,
                subset_median_max_abs_diff=float(abs(median-stored).max()),checked_queries=len(subset),last_training_label=info['last_training_label']))
    # Fully rebuild one representative distribution and both output decisions; remaining forest medians above cover all checkpoints.
    cfg=d.configs()[0];o=c.DEV[0];path=d.folder(cfg,o);info=c.read(path/'complete.json')
    model=lgb.Booster(model_str=(path/'model.txt').read_text(encoding='utf-8'))
    with np.load(path/'leaf_stats.npz',allow_pickle=False) as z:stats=z['statistics']
    query=d.old.extra(np.ascontiguousarray(data.values[:o]),o).reshape(289*217,-1)
    full=d.distribution(model,stats,query);rebuilt,decision=d.decode(d.old.raw(o),full,info['normalizers'])
    differences={}
    for name,p in rebuilt.items():
        saved=np.load(path/f'{name}.npy',allow_pickle=False);np.testing.assert_array_equal(p,saved)
        differences[name]=float(abs(p-saved).max())
    reports=[]
    for row in rows:
        predictions={}
        for o in c.DEV:
            base,delta=d.design(o,row['config'],row['decision']);p=base+delta@np.array(row['coefficients'])
            info=row['predictions'][str(o)];path=c.PROJECT/info['path'];assert c.sha(path)==info['sha256']
            saved=np.load(path,allow_pickle=False);np.testing.assert_allclose(p,saved,rtol=0,atol=1e-8);predictions[o]=p
        report=c.summarize(predictions,c.DEV);assert abs(report['mean_gain_percent']-row['mean_gain_percent'])<1e-10
        assert report['five']==row['five'] and report['four']==row['four']
        reports.append(dict(name=row['name'],mean_gain_percent=report['mean_gain_percent'],metric_wins=report['metric_wins'],eligible=report['eligible']))
    result=dict(source_sha256=c.sha(__file__),registered_sources=d.hashes(),synthetic_risk_check=synthetic_risk_check(),
        twelve_checkpoints=models,representative_full_rebuild=dict(config=cfg['name'],origin=c.DEV[0],maximum_absolute_differences=differences),
        all18_meta_predictions_and_metrics_verified=True,recomputed_reports=reports,
        frozen_sha256=c.sha(d.ROOT/'runs/frozen.json'),selected=[r['name'] for r in frozen['selected']],
        CONF_predictions_read=False,GPU_used=False)
    c.write(d.ROOT/'runs/independent_audit.json',result)
    print('DISTRIBUTION_AUDIT_PASS',len(models),len(reports),differences,flush=True)

if __name__=='__main__':main()
