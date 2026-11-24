import sys,json
import numpy as np
import lightgbm as lgb
from common import P,OLD,OS,EVAL,H,G,resolved,score,load,summarize
sys.path.insert(0,str(OLD))
from train_joint import feature,CONFIG
ARMS=['segmented_three','expanded_capacity_pooled','segmented_half_pool'];WEIGHTS=np.array([.3,.3,.1,.15,.15])


def coefficients(y,b,a):
    yy=y.ravel();aa=a.ravel();n=len(yy);ref=score(y,b);ca=WEIGHTS[0]*aa/ref[0]
    for j,m in [(2,yy>0),(3,yy>=1e4),(4,yy>=1e5)]:ca[m]+=100*WEIGHTS[j]*n*aa[m]/(m.sum()*yy[m]*ref[j])
    return ca,WEIGHTS[1]*aa**2/ref[1]**2


def loss(ca,cs):
    def obj(pred,data):
        e=pred-data.get_label();s=np.sqrt(e*e+.03**2)
        return ca*e/s+cs*e,ca*.03**2/(s*s*s)+cs
    return obj


def main():
    _,y,team,native,balanced=load();extra={f'r70_{o}':team[f'{o}_R70'] for o in OS};fb={o:feature(o,y[:o-290],team,native,extra)[0] for o in OS};preds={};fits={};folder=P/'segmented_models';folder.mkdir(exist_ok=True)
    old=np.load(P/'relative_joint_predictions.npz')
    for o in EVAL+[1728]:
        ix,ch=resolved(o);X=np.stack([fb[s][h] for s,h in ch]).reshape(-1,fb[o].shape[-1]);b=np.stack([team[f'{s}_R70'][h] for s,h in ch]);Y=y[np.array(ix)-290];A=np.maximum(b,1);target=((Y-b)/A).ravel().astype(np.float32);ca,cs=coefficients(Y,b,A)
        xp=fb[o].reshape(-1,X.shape[-1]);base=team[f'{o}_R70'];tg=np.searchsorted([1e4,1e6],b.ravel());fg=np.searchsorted([1e4,1e6],base.ravel());z=np.zeros(base.size);sizes=[]
        for k in range(3):
            m=tg==k;model=lgb.train(dict(CONFIG,num_threads=4,objective=loss(ca[m],cs[m])),lgb.Dataset(X[m],label=target[m]),num_boost_round=180)
            z[fg==k]=model.predict(xp[fg==k],num_threads=4);sizes.append(int(m.sum()));(folder/f'{o}_group{k}.txt').write_text(model.model_to_string(),encoding='utf8')
        big=lgb.train(dict(CONFIG,num_threads=4,num_leaves=21,max_depth=5,objective=loss(ca,cs)),lgb.Dataset(X,label=target),num_boost_round=180)
        (folder/f'{o}_expanded.txt').write_text(big.model_to_string(),encoding='utf8')
        zs={'segmented_three':z.reshape(H,G),'expanded_capacity_pooled':big.predict(xp,num_threads=4).reshape(H,G)}
        parent=balanced[f'p_{o}']
        for arm,zz in zs.items():
            head=np.maximum(base+np.maximum(base,1)*zz,0);preds[f'{arm}_{o}']=parent+.25*np.clip(head-parent,-.1*parent,.1*parent)
        preds[f'segmented_half_pool_{o}']=.5*preds[f'segmented_three_{o}']+.5*old[f'relative_five_loss_{o}']
        fits[str(o)]={'training_max_target':max(ix),'group_sizes':sizes};assert max(ix)<o;print('segmented',o,sizes,flush=True)
    result={'plan':json.loads((P/'segmented_plan.json').read_text()),'fits':fits,'candidates':summarize(preds,y,team,balanced,ARMS)}
    np.savez_compressed(P/'segmented_predictions.npz',**preds);(P/'segmented_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
