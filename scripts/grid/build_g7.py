import numpy as np, pandas as pd, sys
L=lambda x:np.log(np.maximum(x,1)); DL='/mnt/user-data/uploads/AIE1903/relay/dl/'
d2=pd.read_csv('/home/claude/w/grid273_GCAND2_R84_CVSTABLE_MIX_20261120.csv'); cols=d2.columns[1:]; G2=d2[cols].to_numpy(float)
Rg=np.load('/home/claude/w/Rg.npy')
def build(S, a=0.5):
    moe=np.exp(np.mean([L(S[f'{v}_{o}']) for v in ('seg6','four2') for o in (-2,1728)],0))
    G5=G2*np.exp(a*(G2>=5e5)*np.clip(L(moe)-L(G2),-0.4,0.4)); dM=G5-G2
    G6=G2+np.where((dM<0)&(G2>=2e6),0,dM)
    Rh=np.where((G6>=2e6)&(Rg<0),0.5*Rg,Rg); return G5,G6,G6*np.exp(0.1*Rh)
if __name__=='__main__':
    S=np.load(DL+'moeseg2_grid.npz'); G5,G6,G7=build(S)
    ref=lambda f: pd.read_csv('/home/claude/new/'+f)[cols].to_numpy(float)
    for nm,X,f in [('G5',G5,'grid273_GCAND5_MOE_SEG6_FOURIER_A050_20261120.csv'),('G6',G6,'grid273_GCAND6_MOE_NO_PEAK_SHRINK_20261121.csv'),('G7',G7,'grid273_GCAND7_SATSHAPE_FLAT010_HALFBIG_20261121.csv')]:
        print(nm,'max |rel diff| vs submitted file: %.2e'%np.max(np.abs(X/ref(f)-1)))
