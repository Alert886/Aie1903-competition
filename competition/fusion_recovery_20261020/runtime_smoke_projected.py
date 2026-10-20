"""Runtime recovery only: synthetic LSTM and one fixed historical Toto replay."""
from pathlib import Path
import os,sys,json,hashlib,time,argparse,importlib.metadata as md,gc
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    assert not p.exists();p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main(mode):
    import numpy as np,torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    reg=json.loads((ROOT/'smoke_projection_amendment.json').read_text());assert reg['source_sha256']==sha(__file__)
    env=dict(python=sys.version,executable=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
        numpy=np.__version__,gpu=torch.cuda.get_device_name(),protocol_sha256=sha(ROOT/'smoke_projection_amendment.json'),
        source_sha256=sha(__file__),mode=mode,SDPA='MATH',TF32=False,seed=42)
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    if mode=='lstm':
        a=torch.randn(128,128,device='cuda',requires_grad=True);loss=(a@a.T).square().mean();loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(a.grad).all()
        net=torch.nn.LSTM(8,32,batch_first=True).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001)
        x=torch.randn(16,64,8,device='cuda');y=torch.randn(16,32,device='cuda');losses=[]
        for _ in range(5):
            opt.zero_grad();p=net(x)[0][:,-1];loss=(p-y).square().mean();loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters())
            opt.step();losses.append(float(loss.detach()))
        path=ROOT/'runs/lstm_smoke.pt';path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists()
        torch.save(net.state_dict(),path);net.eval()
        with torch.no_grad():before=net(x)[0]
        reloaded=torch.nn.LSTM(8,32,batch_first=True).cuda();reloaded.load_state_dict(torch.load(path,weights_only=True));reloaded.eval()
        with torch.no_grad():after=reloaded(x)[0]
        assert torch.equal(before,after)
        details=dict(passed=True,matrix_backward=True,lstm_forward_backward=True,losses=losses,
            reload_max_abs=float((before-after).abs().max()),saved_weights_sha256=sha(path))
    else:
        import pandas as pd
        from toto2 import Toto2Model
        cp=P/'foundation_toto_20261018/checkpoint'
        for name,digest in reg['checkpoint_sha256'].items():assert sha(cp/name)==digest
        cache=P/reg['cached_native_path'];assert sha(cache)==reg['cached_native_sha256']
        values=pd.read_csv(P/'lstm_scratch/data/cell_217_train.csv').iloc[:,:].to_numpy()
        # Only visible target values are read into the model; no metrics or future labels.
        x=np.ascontiguousarray(values[720-576:720,1:].astype(np.float32).T)
        t=torch.as_tensor(x[None],device='cuda')
        model=Toto2Model.from_pretrained(cp,local_files_only=True,token=False).to('cuda').eval()
        def forward():
            with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
                z=model.forecast(dict(target=t,target_mask=torch.ones_like(t,dtype=torch.bool),
                    series_ids=torch.zeros(t.shape[:2],dtype=torch.long,device='cuda')),
                    horizon=289,decode_block_size=None,has_missing_values=False)
                return z.float().cpu().numpy()[:,0].transpose(1,0,2)
        result=np.maximum(forward(),0.);rep=np.maximum(forward(),0.);assert np.array_equal(result,rep)
        old=np.load(cache,allow_pickle=False);assert old.shape==result.shape==(217,9,289)
        error=abs(result.astype(float)-old);relative=error/np.maximum(abs(old),1.)
        # This is a portability diagnostic, not a new accuracy score or overwritten prediction.
        details=dict(passed=bool(np.isfinite(result).all() and np.allclose(result[:,4],old[:,4],rtol=1e-5,atol=.001)),
            output_shape=list(result.shape),repeat_max_abs=0.,cached_max_abs=float(error.max()),
            cached_max_relative=float(relative.max()),cached_median_relative=float(np.median(relative)),
            point_median_max_abs=float(error[:,4].max()),point_median_max_relative=float(relative[:,4].max()),point_median_allclose=bool(np.allclose(result[:,4],old[:,4],rtol=1e-5,atol=.001)),all_quantiles_allclose=bool(np.allclose(result,old,rtol=1e-5,atol=.001)),cache_bitwise_equal=bool(np.array_equal(result,old)),replay_rtol=1e-5,replay_atol=.001,
            input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),cached_sha256=sha(cache),accuracy_scores_computed=False,
            parameters=sum(p.numel() for p in model.parameters()),toto_version=md.version('toto-2'))
    torch.cuda.synchronize()
    write(ROOT/f'runs/{mode}_projected_smoke.json',dict(**env,**details,elapsed_seconds=time.monotonic()-start,
        peak_memory_bytes=torch.cuda.max_memory_allocated()))
    print('RECOVERY_SMOKE',mode,json.dumps(details),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['lstm','toto']);main(a.parse_args().mode)
