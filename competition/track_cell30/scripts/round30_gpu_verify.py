"""Independent model construction/reload and real loss masking checks."""
from round30_neural import *
import platform

def main():
    d=Data();completed=list((OUT/'neural').glob('*/*/*/complete.json'));assert len(completed)==56
    checkpoints=0
    for rec in completed:
        item=read(rec);assert item['reload_exact'] and item['identity']['source']==sha(ROOT/'round30_neural.py')
        for step in STEPS:
            saved=torch.load(rec.parent/f'weights{step}.pt',weights_only=True)
            cfg=core.Config(**saved['config']);runtime(cfg.seed);bank=core.Bank(d,saved['origin'],cfg,'cuda')
            model=Model(cfg).cuda();model.load_state_dict(saved['state_dict'])
            np.testing.assert_array_equal(infer(model,bank),np.load(rec.parent/f'prediction{step}.npy'))
            checkpoints+=1;del model,bank;torch.cuda.empty_cache()
    cfg=core.Config(cells=30,width=64,transform='asinh');runtime(42);bank=core.Bank(d,720,cfg,'cuda')
    batch=bank.batch(torch.tensor([len(bank.origins)-2],device='cuda'));p=torch.ones_like(batch['y'])*7e5
    actual=float(objective(p,batch,bank.scales,.5));w=batch['weight'].expand_as(p).cpu().numpy();e=(p-batch['y']).cpu().numpy()
    expected=.5*(w*abs(e)).sum()/w.sum()/bank.scales['MAE']+.5*np.sqrt((w*e*e).sum()/w.sum()+1)/bank.scales['RMSE']
    np.testing.assert_allclose(actual,expected,rtol=1e-6)
    altered={k:v.clone() if torch.is_tensor(v) else v for k,v in batch.items()}
    altered['y'][~altered['mask'].expand_as(altered['y'])]=1e10
    torch.testing.assert_close(objective(p,batch,bank.scales,.5),objective(p,altered,bank.scales,.5),rtol=0,atol=0)
    checks=[read(p) for p in (OUT/'neural').glob('*/*/576/learning_check.json')]
    assert len(checks)==8 and all(r['after']<r['before'] and r['future_prefix_invariance'] for r in checks)
    write(OUT/'gpu_verification.json',dict(training_runs=56,fresh_model_checkpoints_replayed=checkpoints,learning_checks=8,
        actual_dual_loss_checked=True,masked_future_targets_ignored=True,python=platform.python_version(),torch=torch.__version__,
        numpy=np.__version__,gpu=torch.cuda.get_device_name(0),source=sha(__file__)))
    print('GPU_VERIFIED30',checkpoints,flush=True)

if __name__=='__main__':main()
