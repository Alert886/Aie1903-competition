"""Bind exactly the independently frozen recipes, keeping DEV/CONF access separate."""
from pathlib import Path
import argparse
import shape as s
b=s.b;ROOT=s.ROOT;PARENT=s.PARENT

def entry(family,name,upstream,relative):
    p=PARENT/upstream/'runs/frozen.json'
    return {'family':family,'name':name,'upstream_candidate':relative,'upstream_frozen_path':p.relative_to(PARENT).as_posix(),
            'upstream_frozen_sha256':b.sha(p),'predictions':{}}

def info(p):return {'path':p.relative_to(PARENT).as_posix(),'sha256':b.sha(p)}

def development():
    target=ROOT/'development_packet.json';assert not target.exists();items=[]
    pure=b.read(PARENT/'lstm_midband_next/runs/frozen.json')
    for r in pure['ranked_candidates'][:2]:
        item=entry('pure','pure_'+r['id'],'lstm_midband_next',r['id'])
        for o in b.DEV:
            p=PARENT/'lstm_midband_next'/r['development_paths'][str(o)]
            assert b.sha(p)==r['development_sha256'][str(o)];item['predictions'][str(o)]=info(p)
        items.append(item)
    fusion=b.read(PARENT/'fusion_margin_next/runs/handoff_development.json')
    for r in fusion['candidates'][:2]:
        item=entry('fusion','fusion_'+r['name'],'fusion_margin_next',r['name'])
        assert item['upstream_frozen_sha256']==fusion['frozen_sha256'];item['predictions']=r['development_predictions'];items.append(item)
    for r in b.read(ROOT/'runs/frozen.json')['selected'][:2]:
        item=entry('shape','shape_'+r['name'],'accuracy_shape_next',r['name'])
        item['predictions']={str(o):info(ROOT/f"runs/development/{r['name']}/{o}.npy") for o in b.DEV};items.append(item)
    b.write(target,{'candidates':items})
    print('DEV_PACKET',[x['name'] for x in items])

def confirmation():
    assert (ROOT/'runs/joint_frozen.json').exists();target=ROOT/'confirmation_packet.json';assert not target.exists()
    items=b.read(ROOT/'joint_binding.json')['candidates']
    for item in items:
        assert b.sha(PARENT/item['upstream_frozen_path'])==item['upstream_frozen_sha256'];item['predictions']={};name=item['upstream_candidate']
        for o in b.CONFIRM+[1728]:
            if item['family']=='pure':
                p=PARENT/'lstm_midband_next'/f'runs/final/{name}/42/{o}.npy'
            elif item['family']=='fusion':p=PARENT/f'fusion_margin_next/runs/final/{name}/{o}.npy'
            else:p=ROOT/f'runs/final/{name}/{o}.npy'
            item['predictions'][str(o)]=info(p)
    b.write(target,{'candidates':items});print('CONF_PACKET',len(items))

def audit():
    items=[]
    for jsonpath,folder,route in [(ROOT/'runs/frozen.json',ROOT/'runs/final','shape'),
                                 (ROOT/'runs/joint_frozen.json',ROOT/'runs/joint_final','joint'),
                                 (PARENT/'fusion_margin_next/runs/frozen.json',PARENT/'fusion_margin_next/runs/final','fusion')]:
        for r in b.read(jsonpath)['selected']:
            name=r['name'];out=folder/name
            items.append({'name':route+'_'+name,'route':route,'predictions':{str(o):info(out/f'{o}.npy') for o in b.ALL+[1728]},'csv':(out/'candidate.csv').relative_to(PARENT).as_posix()})
    for seed in ['42','equal_average']:
        out=PARENT/f'lstm_midband_next/runs/final/ensemble/{seed}'
        if out.exists():items.append({'name':'pure_ensemble_'+seed,'route':'pure_only','predictions':{str(o):info(out/f'{o}.npy') for o in b.ALL+[1728]},'csv':(out/'candidate.csv').relative_to(PARENT).as_posix()})
    b.write(ROOT/'audit_packet.json',{'candidates':items});print('AUDIT_PACKET',len(items))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['development','confirmation','audit']);a=p.parse_args();globals()[a.command]()
