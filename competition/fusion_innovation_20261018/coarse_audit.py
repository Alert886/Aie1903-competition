"""Independent DEV audit of completed coarse pilot; no new fitting or selection."""
from pathlib import Path
import os,sys,json,hashlib
os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_NUM_THREADS']='4'
sys.dont_write_bytecode=True
import numpy as np
import coarse_run as c

def main():
    c.guard();data=c.Data();frozen=c.read(c.ROOT/'runs/frozen.json');rows=c.read(c.ROOT/'runs/screen.json')
    assert frozen['selected']==[] and frozen['screen_sha256']==c.sha(c.ROOT/'runs/screen.json')
    controls={r['objective']:r for r in rows if r['config'] is None};checks=[]
    for cfg in c.configs():
        for o in c.DEV:
            folder=c.expert_dir(cfg,o);info=c.read(folder/'complete.json')
            assert info['model_sha256']==c.sha(folder/'model.npz')
            with np.load(folder/'model.npz',allow_pickle=False) as model:arrays=dict(model)
            assert arrays['last_label'].max()<o
            p=c.coarse_predict(data.values,o,cfg,arrays);saved=np.load(folder/'coarse_log.npy',allow_pickle=False)
            assert np.array_equal(p,saved)
            b=cfg['block'];future=np.ascontiguousarray(data.values[o:o+288]).reshape(288//b,b,217)
            truth=np.log1p(future.mean(1)) if cfg['target']=='arithmetic' else np.log1p(future).mean(1)
            base=c.current(o)[:288].reshape(288//b,b,217)
            baseline=np.log1p(base.mean(1)) if cfg['target']=='arithmetic' else np.log1p(base).mean(1)
            log_mae_ratio=float(abs(p-truth).mean()/abs(baseline-truth).mean())
            _,delta=c.design(o,cfg,p)
            assert np.array_equal(delta[288],np.zeros((217,2)))
            checks.append(dict(config=cfg['name'],origin=o,reloaded_exact=True,
                               log_coarse_MAE_ratio_to_current=log_mae_ratio,
                               final_step_increment_exactly_zero=True,max_training_label=int(arrays['last_label'].max())))
    recomputed=[]
    for row in rows:
        predictions={}
        for o in c.DEV:
            base,d=c.design(o,row['config']);prediction=base+d@np.array(row['coefficients'])
            info=row['predictions'][str(o)];path=c.PROJECT/info['path']
            assert c.sha(path)==info['sha256'];saved=np.load(path,allow_pickle=False)
            np.testing.assert_array_equal(prediction,saved)
            predictions[o]=saved
        report=c.summarize(predictions,c.DEV)
        assert report['five']==row['five'] and report['four']==row['four']
        assert abs(report['mean_gain_percent']-row['mean_gain_percent'])<1e-10
        recomputed.append(dict(name=row['name'],mean_gain_percent=report['mean_gain_percent'],
                              metric_wins=report['metric_wins'],five=report['five'],four=report['four']))
    # Test both nonzero directions, not just the calibration-only derivative.
    cfg=c.configs()[2];designs=[c.design(o,cfg) for o in c.DEV]
    base=np.stack([x[0] for x in designs]);d=np.stack([x[1] for x in designs]);y=np.stack([data.values[o:o+289] for o in c.DEV])
    score=c.Scores(y,base,d);x=np.array([.12345,.0004321]);v,g=score(x);errors=[]
    for j in range(2):
        # A tiny step avoids absolute-value crossings near the chosen parameter.
        step=np.zeros(2);step[j]=1e-9
        fd=(score(x+step)[0]-score(x-step)[0])/(2e-9)
        errors.append(float(abs(fd-g[...,j]).max()))
    assert max(errors)<1e-4
    expert_weights=[abs(r['coefficients'][0]) for r in rows if r['config']]
    result=dict(source_sha256=c.sha(__file__),coarse_source_sha256=c.sha(c.__file__),
        frozen_sha256=c.sha(c.ROOT/'runs/frozen.json'),model_reloads=checks,
        all26_metric_reports_and_predictions_exact=True,recomputed=recomputed,
        nonzero_expert_and_calibration_gradient_max_errors=errors,
        maximum_expert_blend_weight=float(max(expert_weights)),
        current_retained=True,new_candidate_count=0,CONF_predictions_read=False,
        controls={key:{field:row[field] for field in ['name','coefficients','mean_gain_percent','metric_gain_percent','metric_wins','improved_origins']} for key,row in controls.items()},
        failure_interpretation='This fixed independent coarse ridge family supplied no useful bounded direction over the current forecast. This is not evidence that all coarse-resolution methods fail. Oracle totals were not attainable predictions.',
        no_final_CSV_reason='No candidate met predeclared four/five metric retention on DEV; stopped before CONF/final training.',GPU_used=False)
    c.write(c.ROOT/'runs/coarse_independent_audit.json',result)
    print(json.dumps(dict(passed=True,model_reloads=len(checks),gradient_errors=errors,
        maximum_expert_weight=max(expert_weights),coarse_log_MAE_ratio_range=[min(x['log_coarse_MAE_ratio_to_current'] for x in checks),max(x['log_coarse_MAE_ratio_to_current'] for x in checks)])))

if __name__=='__main__':main()
