"""Second, explicitly exploratory round; freeze before reading reused confirmation windows."""
import argparse
from support import *
from finalize import apply_recipe, check_frozen


def freeze():
    check_frozen()
    target=ROOT/'runs/margin_frozen.json'
    assert not target.exists(), 'Never overwrite a frozen experiment'
    rows=read_json(ROOT/'runs/margin/screen.json')
    selected=[r for r in rows if r['strict_pass'] and r['optimizer_success']][:2]
    assert len(selected)==2
    state={'selected':selected,'time_unix':time.time(),
           'registration_sha256':sha(ROOT/'runs/margin_protocol.json'),
           'source_sha256':{n:sha(ROOT/n) for n in ['margin_search.py','margin_finalize.py','neural.py','support.py']},
           'selection':'Top two weakest-four development margins; no confirmation values used in optimizer',
           'history_previously_exposed':True}
    write_json(target,state)
    print('MARGIN_FROZEN',[r['name'] for r in selected],flush=True)


def checked():
    check_frozen();f=read_json(ROOT/'runs/margin_frozen.json')
    assert f['registration_sha256']==sha(ROOT/'runs/margin_protocol.json')
    for n,h in f['source_sha256'].items():assert sha(ROOT/n)==h,n
    return f


def auxiliary(member,origin):
    from neural import configurations,train
    name,step=member.split('@');step=int(step)
    cfg=next(c for c in configurations() if c.name==name)
    train(cfg,origin)
    return np.load(ROOT/f'runs/neural/{name}/seed42/{origin}/prediction{step:04}.npy')


def confirm():
    f=checked();out=ROOT/'runs/margin_confirmation.json';assert not out.exists()
    # Only the frozen two members are trained and evaluated here.
    records=[]
    for selected in f['selected']:
        name=selected['name'];recipe=selected['recipe'];assert recipe['family']=='neural'
        predictions={o:apply_recipe(recipe,current(o),auxiliary(recipe['member'],o),o) for o in CONFIRM}
        r=evaluate(predictions,CONFIRM);r.update(name=name,recipe=recipe,development=selected)
        r['retained']=bool(selected['strict_pass'] and r['strict_pass'])
        save_predictions(ROOT/'runs/margin_confirmation'/name,predictions);records.append(r)
        print('MARGIN_CONFIRM',name,'gain',100*(1-r['mean_ratio']),'retained',r['retained'],
              [(v['origin'],v['wins'],100*(1-v['relative_mean']),100*(v['worst_ratio']-1)) for v in r['folds']],flush=True)
    write_json(out,records)


def final():
    checked();records=read_json(ROOT/'runs/margin_confirmation.json');out=ROOT/'runs/margin_final'
    assert not (out/'candidates.json').exists();out.mkdir(exist_ok=True);items=[]
    data=Data();import pandas as pd
    for r in records:
        if not r['retained']:continue
        p=apply_recipe(r['recipe'],current(1728),auxiliary(r['recipe']['member'],1728),1728)
        f=pd.DataFrame(p,columns=data.columns);f.insert(0,'timestamp',data.timestamps[1728:])
        path=out/(r['name']+'_candidate.csv');assert not path.exists();f.to_csv(path,index=False)
        loaded=pd.read_csv(path)
        assert loaded.shape==(289,218) and loaded.columns.tolist()==['timestamp',*data.columns]
        assert np.isfinite(loaded[data.columns]).all().all() and (loaded[data.columns]>=0).all().all()
        np.testing.assert_allclose(loaded[data.columns],p,rtol=1e-14,atol=1e-7)
        items.append({'name':r['name'],'file':path.name,'sha256':sha(path),'submitted':False})
    write_json(out/'candidates.json',items);print('MARGIN_EXPORTED',len(items),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','confirm','final']);args=p.parse_args()
    {'freeze':freeze,'confirm':confirm,'final':final}[args.mode]()
