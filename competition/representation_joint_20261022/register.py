"""Seal source bytes and already generated native inputs before joint fitting."""
import common as c

def main():
    files=[c.ROOT/n for n in ['common.py','fit.py','register.py']]
    files += [c.P/'foundation_coordinates_20261022'/n for n in ['common.py','protocol.json','source_registration.json']]
    files += [c.P/'foundation_composition_20261022'/n for n in ['composition.py','protocol.json','source_registration.json']]
    files += [c.P/'mechanism_round_20261020'/n for n in ['evaluation.py','baseline_registration.json']]
    inputs=[]
    for folder in ['foundation_coordinates_20261022','foundation_composition_20261022']:
        root=c.P/folder
        inputs += [root/'runs/frozen.json',root/'runs/development.json']
        for sub in ['runs/native','runs/transforms']:
            d=root/sub
            if d.exists():
                inputs += [p for p in d.rglob('*') if not p.name.startswith('.!!!') and '__pycache__' not in p.parts and p.is_file()]
    c.write(c.ROOT/'source_registration.json',dict(protocol_sha256=c.sha(c.ROOT/'protocol.json'),sources={p.relative_to(c.P).as_posix():c.sha(p) for p in files},inputs={p.relative_to(c.P).as_posix():c.sha(p) for p in inputs}))
    c.guard()
    print('JOINT_REGISTERED')

if __name__=='__main__':main()
