"""Bind DEV-only files before opening new CONF; expand unchanged identities later."""
import argparse
import core as c

def main(final=False):
    if final:assert (c.ROOT/'runs/joint_frozen.json').exists()
    origins=c.ALL+[1728] if final else c.DEV;items=[]
    for family,folder in [('pure','lstm_shapelevel_next'),('fusion','fusion_regime_next'),('seed','accuracy_seed_next')]:
        fp=c.PARENT/f'{folder}/runs/frozen.json';f=c.read(fp)
        for r in f['selected'][:2]:
            predictions={}
            for o in origins:
                if family=='pure':path=c.PARENT/f"{folder}/runs/final/{r['id']}/equal_average/{o}.npy"
                elif family=='fusion':path=c.PARENT/f"{folder}/runs/{'development' if o in c.DEV else 'final'}/{r['name']}/{o}.npy"
                else:path=c.PARENT/f"{folder}/runs/development/{r['name']}/{o}.npy" if o in c.DEV else c.PARENT/f"{folder}/runs/final/{r['name']}/mean/{o}.npy"
                predictions[str(o)]={'path':path.relative_to(c.PARENT).as_posix(),'sha256':c.sha(path)}
            name=family+'_'+(r['id'] if family=='pure' else r['name'])
            items.append({'name':name,'family':family,'frozen_path':fp.relative_to(c.PARENT).as_posix(),
                          'frozen_sha256':c.sha(fp),'predictions':predictions})
    path=c.ROOT/('joint_manifest_final.json' if final else 'joint_manifest_development.json')
    assert not path.exists();c.write(path,{'candidates':items});print(path)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');a=p.parse_args();main(a.final)
