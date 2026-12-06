"""Behavioral checks: prefix isolation, loss equivalence, gates, CSV round-trip."""
from round17_specialists import *
import copy

def local_checks():
    from round17_gate import mature,groups,fit
    from round17_trees import features
    d=Data();assert d.values[d.values>0].min()>=1
    other=copy.deepcopy(d);other.values[1008:]=1e12
    np.testing.assert_array_equal(features(d,1008),features(other,1008))
    aa={o:load(o)['p'] for o in ALL};gg={o:groups(aa[o][...,0],'regime') for o in ALL}
    x=mature(d,aa,gg,1008);z=mature(other,aa,gg,1008)
    for key in x:np.testing.assert_array_equal(x[key],z[key])
    assert x['times'].max()<1008
    beta,_=fit(x,'mae');otherbeta,_=fit(z,'mae');np.testing.assert_array_equal(beta,otherbeta)
    toy_y=np.array([[0,10,20000],[100000,200000,400000]],dtype=float)
    toy_p=np.stack([toy_y*2+10,toy_y],-1)
    pack=dict(y=toy_y,p=toy_p,g=np.ones((*toy_y.shape,1)),times=np.array([0,1]))
    for task in TASKS[:5]:
        b,record=fit(pack,task);assert (b>=0).all();np.testing.assert_allclose(b.sum(-1),1,atol=1e-9)
        pred=(toy_p*b[0]).sum(-1);assert metrics(toy_y,pred)[KEY[task]]<metrics(toy_y,toy_p[...,0])[KEY[task]]*.01
    # Exact residual scaling: L1*scale equals raw L1; squared*scale^2 equals raw squared.
    y=np.array([0,1,2e4,2e5]);b=np.array([5,20,1e4,3e5]);s=np.maximum(b,1e4);r=np.array([.1,-.001,.4,-.3]);p=b+s*r
    np.testing.assert_allclose(abs(r-(y-b)/s)*s,abs(p-y))
    np.testing.assert_allclose((r-(y-b)/s)**2*s**2,(p-y)**2)
    for threshold in [0,1e4,1e5]:
        mask=y>0 if threshold==0 else y>=threshold
        np.testing.assert_allclose((abs(r-(y-b)/s)*s/np.maximum(y,1))[mask],(abs(p-y)/np.maximum(y,1))[mask])
    checked=0
    for path in (OUT/'submissions').glob('*.csv'):
        a=pd.read_csv(path);assert len(a)==289 and a.columns.tolist()==['timestamp']+d.columns
        assert pd.DatetimeIndex(pd.to_datetime(a.timestamp)).equals(d.timestamps[1728:])
        v=a[d.columns].to_numpy();assert np.isfinite(v).all() and (v>=0).all();checked+=1
    write(OUT/'checks_local.json',dict(prefix_features=True,prefix_training_pack=True,prefix_refit_exact=True,
         metric_loss_equivalence=True,toy_gate_all_five=True,csv_checked=checked,source=sha(__file__)))
    print('LOCAL_CHECKS_OK',checked,flush=True)

def torch_checks():
    import scratch_core as core
    from round17_neural_gate import feature,feedback,pack
    d=Data();other=copy.deepcopy(d);other.values[1008:]=1e12;aa={}
    for o in ALL:
        aa[o]=np.stack([load(o)['b']]+[np.load(OUT/'champions'/task/f'prediction_{o}.npy') for task in TASKS[:5]],-1)
    np.testing.assert_array_equal(feature(d,1008,aa[1008],True),feature(other,1008,aa[1008],True))
    np.testing.assert_array_equal(feedback(d,1008,aa),feedback(other,1008,aa))
    xx={o:np.concatenate([feature(d,o,aa[o],True),feedback(d,o,aa)],-1) for o in ALL}
    left=pack(d,aa,xx,1008);right=pack(other,aa,xx,1008)
    for k in left:np.testing.assert_array_equal(left[k],right[k])
    cfg=core.Config(cells=273,width=64,peers=True,prior=1.)
    first=core.Bank(d,1008,cfg,'cpu');second=core.Bank(other,1008,cfg,'cpu')
    for k in ['z','raw','base','globalstats','mu','sd']:np.testing.assert_array_equal(getattr(first,k).numpy(),getattr(second,k).numpy())
    write(OUT/'checks_torch.json',dict(prefix_lstm_bank=True,prefix_gate_features=True,prefix_feedback=True,prefix_gate_labels=True,source=sha(__file__)))
    print('TORCH_PREFIX_CHECKS_OK',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--torch',action='store_true');a=p.parse_args()
    torch_checks() if a.torch else local_checks()
