"""Gate learnability, metric agreement and prediction-information boundaries."""
from round12_gate import *

def main():
    runtime(42);d=Data();aa={o:load(o) for o in ALL};changed=Data();changed.values[864:]=1e12
    before=mature(d,aa,864);after=mature(changed,aa,864)
    for k in before:np.testing.assert_array_equal(before[k],after[k])
    np.testing.assert_array_equal(feature(d,864,aa[864]['p']),feature(changed,864,aa[864]['p']))
    y=np.linspace(0,3*THRESHOLDS[1],35*CELLS).reshape(35,CELLS);b=y*.9+100;p=y*.95+200
    tensor=lambda a:torch.tensor(a,dtype=torch.float32,device='cuda')
    actual=measure(tensor(y),tensor(b),np.arange(35))(tensor(p)).cpu().numpy()
    s=metrics(y,p);r=metrics(y,b);np.testing.assert_allclose(actual,[s[k]/r[k] for k in KEYS],rtol=2e-6,atol=2e-6)
    x=torch.zeros((128,1,26),device='cuda');x[:,0,0]=torch.linspace(-1,1,128,device='cuda')
    pool=torch.tensor([5.,2.,8.,4.,6.],device='cuda').expand(128,1,5);target=torch.where(x[...,0]>0,2.,8.)
    model=Gate(26,'mlp',1.).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.03,weight_decay=.003)
    start=float(((model(x)*pool).sum(-1)-target).square().mean().detach())
    for _ in range(160):
        opt.zero_grad();loss=((model(x)*pool).sum(-1)-target).square().mean();loss.backward();opt.step()
    end=float(((model(x)*pool).sum(-1)-target).square().mean().detach());assert end<.2*start,(start,end)
    rows=[]
    for path in sorted((OUT/'runs').glob('*/result.json')):
        result=read(path)
        for record in result['records']:
            if record.get('fit') is False:continue
            assert record['last_label']<record['origin'] and record['inner_train_last']<record['inner_validation_start']
        o=1728;ck=torch.load(path.parent/f'gate_{o}.pt',weights_only=True);m=Gate(ck['features'],ck['kind'],ck['budget']).cuda();m.load_state_dict(ck['state_dict'])
        # Training normalizes float32 arrays; keep identical dtype for exact replay.
        xx=tensor((aa[o]['x']-np.array(ck['mu'],np.float32))/np.array(ck['sd'],np.float32))
        with torch.no_grad():w=m(xx).double().cpu().numpy()
        w/=w.sum(-1,keepdims=True);np.testing.assert_array_equal(w,np.load(path.parent/f'weights_{o}.npy'))
        np.testing.assert_allclose(w.sum(-1),1,atol=1e-12,rtol=0);assert w.min()>=0 and w[...,0].min()>=1-ck['budget']-1e-6
        pred=(w*aa[o]['p']).sum(-1);np.testing.assert_array_equal(pred,np.load(path.parent/'direct'/f'prediction_{o}.npy'))
        rows.append(dict(run=path.parent.name,weight_reload_exact=True,prediction_reload_exact=True))
    write(OUT/'verification.json',dict(learnability=[start,end],five_metrics_match=True,future_training_inputs_invariant=True,future_features_invariant=True,weights_nonnegative_sum_one=True,final_replays=rows))
    print('CHECKS12',TRACK,len(rows),start,end,flush=True)

if __name__=='__main__':main()
