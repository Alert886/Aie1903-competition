"""Fixed half-strength safeguard, explicitly post-hoc on already exposed history."""
import argparse
from support import *


def checked():
    f=read_json(ROOT/'runs/guard_frozen.json')
    assert f['source_sha256']==sha(__file__)
    assert f['registration_sha256']==sha(ROOT/'runs/guard_protocol.json')
    return f


def freeze():
    target=ROOT/'runs/guard_frozen.json';assert not target.exists()
    registration=read_json(ROOT/'runs/guard_protocol.json');strength=registration['strength'];assert strength==.5
    records=[]
    for row in read_json(ROOT/'runs/margin_frozen.json')['selected']:
        name=row['name']+'_half'
        pp={o:current(o)+strength*(np.load(ROOT/'runs/margin'/row['name']/f'{o}.npy')-current(o)) for o in DEV}
        r=evaluate(pp);r.update(name=name,parent=row['name'],strength=strength,recipe=row['recipe'])
        save_predictions(ROOT/'runs/guard'/name,pp);records.append(r)
    records.sort(key=lambda r:r['mean_ratio'])
    write_json(target,{'selected':records,'source_sha256':sha(__file__),
        'registration_sha256':sha(ROOT/'runs/guard_protocol.json'),'time_unix':time.time(),
        'rule':'No optimization; fixed 0.5 after observed MAPE trade-off. Previously exposed history.'})
    print('GUARD_FROZEN',[(r['name'],100*(1-r['mean_ratio']),r['strict_pass']) for r in records],flush=True)


def confirm():
    target=ROOT/'runs/guard_confirmation.json';assert not target.exists();records=[]
    for selected in checked()['selected']:
        name=selected['name'];parent=selected['parent'];strength=selected['strength']
        pp={o:current(o)+strength*(np.load(ROOT/'runs/margin_confirmation'/parent/f'{o}.npy')-current(o)) for o in CONFIRM}
        r=evaluate(pp,CONFIRM);r.update(name=name,development=selected)
        r['registered_strict_pass']=bool(r['strict_pass'] and selected['strict_pass'])
        allfolds=r['folds']+selected['folds']
        r['user_four_metric_rule_pass']=bool(all(f['wins']>=4 and f['worst_ratio']<=1.02 for f in allfolds)
            and np.mean([f['relative_mean'] for f in allfolds])<1)
        save_predictions(ROOT/'runs/guard_confirmation'/name,pp);records.append(r)
        print('GUARD_CONFIRM',name,'gain',100*(1-r['mean_ratio']),
              'strict',r['registered_strict_pass'],'user4',r['user_four_metric_rule_pass'],
              [(f['origin'],f['wins'],100*(1-f['relative_mean']),100*(f['worst_ratio']-1)) for f in r['folds']],flush=True)
    write_json(target,records)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','confirm']);a=p.parse_args()
    {'freeze':freeze,'confirm':confirm}[a.mode]()
