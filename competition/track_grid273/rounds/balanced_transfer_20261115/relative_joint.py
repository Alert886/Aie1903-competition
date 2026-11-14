import sys,json
import numpy as np
import lightgbm as lgb
from common import P,OLD,OS,EVAL,H,G,resolved,score,load,summarize
sys.path.insert(0,str(OLD))
from train_joint import feature,CONFIG
ARMS={'relative_four_loss':[.35,.35,0,.15,.15],'relative_five_loss':[.3,.3,.1,.15,.15]}


def objective(y,b,a,weights):
    yy=y.ravel();bb=b.ravel();aa=a.ravel();n=len(yy);ref=score(yy,bb);cabs=weights[0]*aa/ref[0]
    for j,mask in [(2,yy>0),(3,yy>=1e4),(4,yy>=1e5)]:
        cabs[mask]+=100*weights[j]*n*aa[mask]/(mask.sum()*yy[mask]*ref[j])
    csq=weights[1]*aa**2/ref[1]**2
    def fun(pred,data):
        e=pred-data.get_label();s=np.sqrt(e*e+.03**2)
        return cabs*e/s+csq*e,cabs*.03**2/(s*s*s)+csq
    return fun


def main():
    _,y,team,native,balanced=load();extra={f'r70_{o}':team[f'{o}_R70'] for o in OS}
    fb={o:feature(o,y[:o-290],team,native,extra)[0] for o in OS};preds={};fits={};folder=P/'relative_models';folder.mkdir(exist_ok=True)
    for o in EVAL+[1728]:
        ix,ch=resolved(o);X=np.stack([fb[s][h] for s,h in ch]).reshape(-1,fb[o].shape[-1]);b=np.stack([team[f'{s}_R70'][h] for s,h in ch]);Y=y[np.array(ix)-290];a=np.maximum(b,1);target=((Y-b)/a).ravel().astype(np.float32)
        assert max(ix)<o and len(ix)==len(set(ix))
        for arm,weights in ARMS.items():
            model=lgb.train(dict(CONFIG,num_threads=4,objective=objective(Y,b,a,weights)),lgb.Dataset(X,label=target),num_boost_round=180)
            xp=fb[o];base=team[f'{o}_R70'];head=np.maximum(base+np.maximum(base,1)*model.predict(xp.reshape(-1,xp.shape[-1]),num_threads=4).reshape(H,G),0)
            parent=balanced[f'p_{o}'];preds[f'{arm}_{o}']=parent+.25*np.clip(head-parent,-.10*parent,.10*parent)
            (folder/f'{arm}_{o}.txt').write_text(model.model_to_string(),encoding='utf8')
        fits[str(o)]={'training_max_target':max(ix),'training_min_target':min(ix),'training_timestamps':len(ix),'points':Y.size};print('trained',o,flush=True)
    result={'plan':json.loads((P/'relative_joint_plan.json').read_text()),'fits':fits,'candidates':summarize(preds,y,team,balanced,list(ARMS))}
    np.savez_compressed(P/'relative_joint_predictions.npz',**preds);(P/'relative_joint_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
