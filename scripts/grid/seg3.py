import numpy as np, pickle
exec(open('/home/claude/w/bank.py').read())
H=pickle.load(open('hist.pkl','rb'))
def sig(o,w=2):
    out=np.zeros((289,273))
    for j in range(289):
        t=o+j; idx=[]; k=t-288
        while k-w>=0:
            idx+= [k+d for d in range(-w,w+1) if 0<=k+d<o]; k-=288
        out[j]=np.log1p(Y[idx]).std(0)
    return out
SIG={o:sig(o) for o in O+[1728]}
pickle.dump(SIG,open('sig.pkl','wb'))
EDGES=[0,0.3,0.6,1,1.5,2.5,5,10,30,1e9]
S=np.linspace(0.4,1.3,46); C=np.concatenate([[0],np.linspace(0.8,3,45)])
def keys(P,T,o_list,mode):
    if mode=='none': return np.zeros(P.shape,int)
    if mode=='sig':
        s=np.concatenate([SIG[o] for o in o_list]); return np.digitize(s,[0.35,0.7])
    if mode=='frac':
        fr=np.concatenate([H[(o,T)][0] for o in o_list]); return np.digitize(fr,[0.2,0.6,0.95])
    if mode=='clock':
        cl=np.concatenate([((np.arange(o,o+289)-2)%288)[:,None]*np.ones((1,273)) for o in o_list]); return ((cl>=72)&(cl<264)).astype(int)  # 6:00-22:00
def fit2(P,Yv,K,T):
    r=P/T; par={}
    for kk in np.unique(K):
        for i in range(len(EDGES)-1):
            m=(r>=EDGES[i])&(r<EDGES[i+1])&(Yv>=T)&(K==kk)
            if m.sum()<40: continue
            p=P[m]; y=Yv[m]
            L=(np.abs(np.maximum(p[None,None,:]*S[:,None,None],C[None,:,None]*T)-y)/y).sum(2)
            a=np.unravel_index(L.argmin(),L.shape); par[(kk,i)]=(S[a[0]],C[a[1]])
    return par
def apply2(P,K,T,par,fallback):
    r=P/T; out=P.copy()
    for i in range(len(EDGES)-1):
        for kk in np.unique(K):
            m=(r>=EDGES[i])&(r<EDGES[i+1])&(K==kk)
            s,c=par.get((kk,i),fallback[i]); out[m]=np.maximum(P[m]*s,c*T)
    return out
def mm(p,y,T): m=y>=T; return 100*(np.abs(p[m]-y[m])/y[m]).mean()
def run(base,T,mode):
    f=src[base][0]; res=[]
    for te in O:
        tr=[o for o in O if o!=te]
        P=np.concatenate([f(o) for o in tr]); Yv=np.concatenate([Y[o:o+289] for o in tr])
        fb=fit2(P,Yv,np.zeros(P.shape,int),T); fb=[fb.get((0,i),(1,1)) for i in range(len(EDGES)-1)]
        par=fit2(P,Yv,keys(P,T,tr,mode),T)
        res.append(mm(apply2(f(te),keys(f(te),T,[te],mode),T,par,fb),Y[te:te+289],T))
    return res
if __name__=='__main__':
  for T in [1e4,1e5]:
    for mode in ['none','sig','frac','clock']:
        r=run('M100K' if T==1e5 else 'FOURCORE',T,mode); print(int(T),mode,np.round(r,3),'%.3f'%np.mean(r))
