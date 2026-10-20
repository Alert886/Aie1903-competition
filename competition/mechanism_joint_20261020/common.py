"""Finite DEV-only combination of three already-produced mechanism directions."""
from pathlib import Path
import sys,importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'mechanism_round_20261020'))
import evaluation as ev
read,write,sha=ev.read,ev.write,ev.sha
DEV,CONF=ev.DEV,ev.CONF
METHODS=['joint'];MAIN=METHODS;EXCLUDES=[None,0,1,2,3,4]
def load_module(name,folder):
 spec=importlib.util.spec_from_file_location(name,P/folder/'common.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
comp=load_module('_joint_complement','complementary_groups_20261020')
boost=load_module('_joint_boost','subspace_reliability_20261020')
def guard():
 reg=read(ROOT/'source_registration.json')
 assert reg['protocol_sha256']==sha(ROOT/'protocol.json')
 for name,h in reg['sources'].items():assert sha(P/name)==h,name
 for name,h in reg['inputs'].items():assert sha(P/name)==h,name
 ev.verify_baseline();return read(ROOT/'protocol.json')
def design(o,method,control=False):
 assert o in DEV,'No confirmation authorized for this DEV-only implementation'
 g,db=boost.design(o,'uniform_boost')
 if control:return g,db
 _,dc=comp.design(o,'complement')
 dh=np.load(P/f'fusion_huber_decision_20261020/runs/directions/local_iqr_huber/{o}.npy',allow_pickle=False)
 d=np.stack([dc[...,0],dh,db[...,0],g],-1)
 assert np.isfinite(d).all() and (abs(d[...,:-1])<=.5*g[...,None]+1e-8).all()
 return g,d
