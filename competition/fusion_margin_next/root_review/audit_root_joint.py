"""Independent read-only audit of the root joint experiment. Writes here only."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PARENT=HERE.parents[1]
TARGET=PARENT/'accuracy_shape_next'
sys.path.insert(0,str(PARENT/'lstm_scratch'))
from lstm_lab.core import Data,metrics,METRICS,sha
DEV=[720,864,1008];CONF=[576,1152,1439];ALL=sorted(DEV+CONF)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def metric(y,p):
    err=np.abs(y-p)
    return np.array([err.mean(),np.sqrt(np.mean(err*err)),100*np.mean(err/y),
                     100*np.mean(err[y>=3e5]/y[y>=3e5]),100*np.mean(err[y>=1e6]/y[y>=1e6])])

def hats(base):
    anchors=np.log([5e4,1.5e5,3e5,1e6,3e6]);v=np.clip(np.log(np.maximum(base,1)),anchors[0],anchors[-1])
    # Piecewise interpolation of the identity matrix gives the same five hats.
    return np.stack([np.interp(v,anchors,np.eye(5)[k]) for k in range(5)],axis=-1)

def baseline(origin,protocol):
    p=PARENT/f'foundation_scale_next/runs/final/asinh_c288_q35_mean/{origin}.npy'
    assert sha(p)==protocol['baseline_hashes'][str(origin)]
    return np.load(p,allow_pickle=False)

def reconstruct(row,origin,binding,protocol):
    base=baseline(origin,protocol);load=hats(base);n=row['groups']
    gates=load if n==5 else np.broadcast_to(np.eye(3)[np.minimum(np.arange(289)//96,2)][:,None,:],(289,217,3)) if n==3 else np.ones((289,217,1))
    entries=[x for x in binding['candidates'] if row['family']=='all' or x['family']==row['family']]
    coefficients=np.array(row['coefficients']);mix=len(entries)*n
    assert len(coefficients)==mix+5 and (coefficients[:mix]>=0).all() and (coefficients[:mix]<=.4+1e-10).all()
    totals=coefficients[:mix].reshape(-1,n).sum(0)
    assert totals.max()<=.7+1e-7 and abs(coefficients[mix:]).max()<=.01+1e-10
    columns=[];names=[]
    for item in entries:
        pp=item['predictions'][str(origin)];p=PARENT/pp['path'];assert sha(p)==pp['sha256']
        a=np.load(p,allow_pickle=False);assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
        delta=np.expm1(np.log1p(base)+np.clip(np.log1p(a)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        for j in range(n):columns.append(delta*gates[...,j]);names.append(item['name']+f'_g{j}')
    for j in range(5):columns.append(base*load[...,j]);names.append(f'calibration{j}')
    assert names==row['feature_names'] and np.max(abs(gates.sum(-1)-1))<1e-12
    result=np.maximum(base+np.stack(columns,axis=-1)@coefficients,0)
    return result,{'groups':n,'member_count':len(entries),'gate_weight_sums':totals.tolist(),'calibration':coefficients[mix:].tolist()}

def summarize(ratios):
    r=np.asarray(ratios);return {'mean_gain_percent':float(100*(1-r.mean())),
        'metric_gain_percent':dict(zip(METRICS,(100*(1-r.mean(0))).tolist())),
        'mean_metric_wins':int((r.mean(0)<1-1e-8).sum()),'improved_origins':int((r.mean(1)<1).sum()),
        'worst_single_deterioration_percent':float(max(0,100*(r.max()-1)))}

def main(stage):
    data=Data();protocol=read(TARGET/'protocol.json');jointprotocol=read(TARGET/'joint_protocol.json');f=read(TARGET/'runs/joint_frozen.json')
    assert protocol['baseline']==jointprotocol['baseline']=='asinh_c288_q35_mean'
    assert protocol['source_sha256']==sha(TARGET/'shape.py') and protocol['data']==data.fingerprint
    assert jointprotocol['source_sha256']==sha(TARGET/'joint.py') and jointprotocol['parent_protocol_sha256']==sha(TARGET/'protocol.json')
    assert f['source_sha256']==sha(TARGET/'joint.py') and f['protocol_sha256']==sha(TARGET/'joint_protocol.json')
    assert f['binding_sha256']==sha(TARGET/'joint_binding.json')
    devbinding=read(TARGET/'joint_binding.json');assert devbinding['protocol_sha256']==sha(TARGET/'joint_protocol.json')
    for item in devbinding['candidates']:
        assert sha(PARENT/item['upstream_frozen_path'])==item['upstream_frozen_sha256']
        assert set(item['predictions'])==set(map(str,DEV))
    screen=read(TARGET/'runs/joint_screen.json');eligible=[r for r in screen if r['feasible'] and r['preferred_five']]
    a=max(eligible,key=lambda r:(round(r['current']['weakest_mean_metric_gain_percent'],5),r['current']['mean_gain_percent']));z=max(eligible,key=lambda r:r['current']['mean_gain_percent'])
    assert [r['name'] for r in f['selected']]==[a['name']]+([z['name']] if z['name']!=a['name'] else [])
    origins=DEV;binding=devbinding;confirmed=None
    if stage=='final':
        confirmed=read(TARGET/'runs/joint_confirmation.json')
        assert confirmed['frozen_sha256']==sha(TARGET/'runs/joint_frozen.json') and confirmed['binding_sha256']==sha(TARGET/'joint_confirmation_binding.json')
        binding=read(TARGET/'joint_confirmation_binding.json');origins=ALL+[1728]
        for d,e in zip(devbinding['candidates'],binding['candidates']):
            assert d['name']==e['name'] and d['family']==e['family'] and d['upstream_frozen_sha256']==e['upstream_frozen_sha256']
            for o in DEV:assert d['predictions'][str(o)]==e['predictions'][str(o)]
    reports=[]
    for row in f['selected']:
        ratios={};folds=[];maxdiff=0.;coef=None
        for o in origins:
            rebuilt,coef=reconstruct(row,o,binding,protocol)
            directory='joint_final' if stage=='final' else 'joint_development'
            path=TARGET/f'runs/{directory}/{row["name"]}/{o}.npy';saved=np.load(path,allow_pickle=False)
            diff=float(np.max(abs(rebuilt-saved)));assert diff<1e-7;maxdiff=max(maxdiff,diff)
            if o==1728:continue
            y=data.values[o:o+289];m=metric(y,saved);ref=metric(y,baseline(o,protocol));r=m/ref;ratios[o]=r
            np.testing.assert_allclose(m,[metrics(y,saved)[k] for k in METRICS],rtol=1e-12)
            source_row=next(x for x in (next(x for x in confirmed['results'] if x['name']==row['name'])['all_six']['folds'] if confirmed else row['folds']) if x['origin']==o)
            np.testing.assert_allclose(r,source_row['current']['ratios'],rtol=1e-12)
            folds.append({'origin':o,'ratios':r.tolist(),'gain_percent':float(100*(1-r.mean())),'prediction_sha256':sha(path)})
        report={'name':row['name'],'coefficient_bounds':coef,'reconstruction_max_abs':maxdiff,'development':summarize([ratios[o] for o in DEV]),'folds':folds}
        if stage=='final':
            report['confirmation']=summarize([ratios[o] for o in CONF]);report['all_six']=summarize([ratios[o] for o in ALL])
            path=TARGET/f'runs/joint_final/{row["name"]}/candidate.csv';frame=pd.read_csv(path,parse_dates=['timestamp'])
            assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*data.columns]
            assert pd.DatetimeIndex(frame.timestamp).equals(data.timestamps[1728:])
            value=frame[data.columns].to_numpy();assert np.isfinite(value).all() and (value>=0).all()
            np.testing.assert_allclose(value,np.load(path.with_name('1728.npy')),rtol=1e-12,atol=1e-8)
            expected=next(x for x in confirmed['results'] if x['name']==row['name']);assert expected['csv_sha256']==sha(path)
            report['csv_sha256']=sha(path)
            report['unique_timestamp_views']={}
            forecast_cache={o:np.load(path.parent/f'{o}.npy',allow_pickle=False) for o in ALL}
            base_cache={o:baseline(o,protocol) for o in ALL}
            for rule in ['earliest_origin','latest_origin']:
                selection={}
                for o in (ALL[::-1] if rule=='earliest_origin' else ALL):
                    for h in range(289):selection[o+h]=(o,h)
                times=sorted(selection)
                for t in times:
                    valid=[o for o in ALL if o<=t<=o+288]
                    assert selection[t][0]==(min(valid) if rule=='earliest_origin' else max(valid))
                values=np.stack([forecast_cache[selection[t][0]][selection[t][1]] for t in times])
                bases=np.stack([base_cache[selection[t][0]][selection[t][1]] for t in times])
                ratio=metric(data.values[times],values)/metric(data.values[times],bases)
                report['unique_timestamp_views'][rule]={'unique_timestamps':len(times),
                    'mean_zero_based_lead':float(np.mean([selection[t][1] for t in times])),
                    'mean_gain_percent':float(100*(1-ratio.mean())),
                    'metric_gain_percent':dict(zip(METRICS,(100*(1-ratio)).tolist())),
                    'note':'Pooled unique-timestamp metrics, not the primary equal-fold ratio mean; diagnostic only.'}
            auditpath=TARGET/'runs/independent_audit.json'
            if auditpath.exists():
                rootrow=next(x for x in read(auditpath)['results'] if x['name']=='joint_'+row['name'])
                for key in ['mean_gain_percent','worst_single_deterioration_percent']:
                    assert abs(rootrow['current'][key]-report['all_six'][key])<1e-9
                for key in METRICS:assert abs(rootrow['current']['metric_gain_percent'][key]-report['all_six']['metric_gain_percent'][key])<1e-9
                report['root_independent_audit_matches']=True
        reports.append(report)
    out={'stage':stage,'reference':'asinh_c288_q35_mean','source_sha256':sha(__file__),'joint_frozen_sha256':sha(TARGET/'runs/joint_frozen.json'),
         'all_chain_hashes_verified':True,'data_fingerprint':data.fingerprint,'selection_rule_reproduced':True,'results':reports,'created_epoch':time.time()}
    write(HERE/f'joint_{stage}_audit.json',out)
    print(json.dumps({'stage':stage,'hashes_ok':True,'results':[{'name':r['name'],'development':r['development'],'all_six':r.get('all_six'),'root_audit_matches':r.get('root_independent_audit_matches')} for r in reports]},ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['dev','final'],default='dev');main(parser.parse_args().stage)
