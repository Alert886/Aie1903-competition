"""Finite combination of independently registered representation mechanisms."""
from pathlib import Path
import sys,importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'mechanism_round_20261020'))
import evaluation as ev
read,write,sha=ev.read,ev.write,ev.sha
DEV,CONF=ev.DEV,ev.CONF
METHODS=['joint'];MAIN=METHODS;EXCLUDES=[None,0,1,2,3,4]

def module(name,folder,file):
    spec=importlib.util.spec_from_file_location(name,P/folder/file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

coords=module('_coordinate_design','foundation_coordinates_20261022','common.py')
comp=module('_composition_design','foundation_composition_20261022','composition.py')

def guard():
    reg=read(ROOT/'source_registration.json')
    assert reg['protocol_sha256']==sha(ROOT/'protocol.json')
    for n,h in reg['sources'].items():assert sha(P/n)==h,n
    for n,h in reg['inputs'].items():assert sha(P/n)==h,n
    coords.guard();comp.guard();ev.verify_baseline()
    return read(ROOT/'protocol.json')

def design(o,method,control=False):
    assert o in DEV
    g,dc=coords.design(o,'identity' if control else 'pca')
    methods=['raw_closure_control'] if control else ['raw_share','clr_share']
    directions=[dc[...,0]]
    for m in methods:
        b,d=comp.design(o,m)
        np.testing.assert_array_equal(b,g)
        directions.append(d[...,0])
    directions.append(g)
    d=np.stack(directions,-1)
    assert np.isfinite(d).all() and (abs(d[...,:-1])<=.5*g[...,None]+1e-8).all()
    return g,d

def standalone_gain():
    gains=[0.]
    for folder in ['foundation_coordinates_20261022','foundation_composition_20261022']:
        record=read(P/folder/'runs/frozen.json')
        gains.extend(r['current']['mean_gain_percent'] for r in record['selected'])
    return max(gains)
