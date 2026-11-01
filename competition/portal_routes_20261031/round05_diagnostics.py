"""Fixed-training-window loss and held-origin calibration diagnostics."""
import torch,gc
from round05_quantile_lstm import setup,configuration,model_for,objective,ARMS,pure,core
from round05_protocol import *

def main():
    setup();core.runtime(42);data=Data();rows=[];coverage=[]
    for o in ORIGINS[:-1]:
        banks={}
        for arm in ARMS:
            cfg=configuration(arm,42)
            if cfg.transform not in banks:
                bank,unused=pure.make(cfg,data,o);banks[cfg.transform]=bank;del unused
            bank=banks[cfg.transform]
            ids=torch.tensor(np.linspace(0,len(bank.origins)-2,min(8,len(bank.origins)-1)).astype(int),device='cuda')
            batch=bank.batch(ids)
            for step in [500,1000]:
                path=OUT/'pure'/arm/'s42'/str(o)
                model=model_for(cfg,arm);model.load_state_dict(torch.load(path/f'step{step}.pt',weights_only=True)['state_dict']);model.eval()
                with torch.inference_mode():value=float(objective(model(batch),batch,cfg,bank,arm))
                prediction=np.load(path/f'prediction{step}.npy')
                rows.append(dict(arm=arm,origin=o,step=step,seed=42,fixed_training_loss=value,
                    outer_scores=evaluate(data,o,prediction)))
                if arm!='point_log':
                    q=np.mean([np.load(OUT/'pure'/arm/f's{s}'/str(o)/f'quantiles{step}.npy') for s in [42,1903]],axis=0)
                    y=data.values[o:o+289]
                    coverage.append(dict(arm=arm,origin=o,step=step,
                        q10_q90_coverage=float(((y>=q[0])&(y<=q[8])).mean()),
                        y_below_median=float((y<=q[4]).mean()),
                        note='Nominal central coverage is 0.8; atoms at zero affect equality. Quantile averaging is not guaranteed calibrated.'))
                del model;torch.cuda.empty_cache()
        del banks;gc.collect();torch.cuda.empty_cache()
    summary=[]
    for arm in ARMS:
        first=[r for r in rows if r['arm']==arm and r['step']==500]
        last=[r for r in rows if r['arm']==arm and r['step']==1000]
        summary.append(dict(arm=arm,train500=float(np.mean([r['fixed_training_loss'] for r in first])),
            train1000=float(np.mean([r['fixed_training_loss'] for r in last])),
            validation_1000_vs_500=compare([r['outer_scores'] for r in last],[r['outer_scores'] for r in first])))
    write(OUT/'pure/diagnostics.json',dict(fixed_windows=rows,coverage=coverage,summary=summary,source=sha(__file__)))
    print('DIAGNOSTICS05',TRACK,summary,flush=True)

if __name__=='__main__':main()
