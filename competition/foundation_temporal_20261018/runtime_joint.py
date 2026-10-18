"""Additional raw caches for a separate, globally frozen parent joint recipe.

Does not modify the original temporal empty freeze, fit models, or score CONF.
"""
import os,sys,time,gc,argparse,importlib.metadata as metadata
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
sys.dont_write_bytecode=True
import numpy as np
import temporal as t
import runtime as original
J=t.P/'temporal_round_20261018'

def register():
    t.guard();f=t.read(J/'joint_frozen.json');assert f['selected']
    assert f['protocol_sha256']==t.c.sha(J/'joint_protocol.json')
    assert f['development_sha256']==t.c.sha(J/'joint_development.json')
    assert f['input_binding_sha256']==t.c.sha(J/'joint_input_binding.json')
    wanted={name for row in f['selected'] for name in row['directions']}
    cfgs=[cfg for cfg in t.configs() if cfg['name'] in wanted]
    t.write(t.ROOT/'joint_runtime_registration.json',dict(created_unix=time.time(),
        source_sha256=t.c.sha(__file__),original_protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),
        original_source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json'),
        joint_protocol_sha256=t.c.sha(J/'joint_protocol.json'),joint_frozen_sha256=t.c.sha(J/'joint_frozen.json'),
        joint_development_sha256=t.c.sha(J/'joint_development.json'),
        joint_input_binding_sha256=t.c.sha(J/'joint_input_binding.json'),
        configurations=cfgs,origins=t.c.CONF+[1728],
        scope='Raw expert predictions for separately selected parent joint recipe; original temporal branch remains empty-frozen.',
        no_scoring=True,no_fitting=True,no_new_selection=True,
        release='Require parent global_frozen confirmation_authorized, exact joint_frozen binding, every global files SHA and runtime source in confirmation_sources. No execution before GPU handoff.',
        deterministic='Identical original checkpoint, source, native q.5 and strict MATH settings; future mutation/repeat/reload checks. Save original forecast metadata plus separate joint_provenance receipt.'))
    print('JOINT_RUNTIME_REGISTERED',t.c.sha(t.ROOT/'joint_runtime_registration.json'),t.c.sha(__file__),flush=True)

def guard():
    t.guard(checkpoint=True);r=t.read(t.ROOT/'joint_runtime_registration.json')
    assert r['source_sha256']==t.c.sha(__file__)
    for field,path in [('original_protocol_sha256',t.ROOT/'protocol.json'),
        ('original_source_registration_sha256',t.ROOT/'source_registration.json'),
        ('joint_protocol_sha256',J/'joint_protocol.json'),('joint_frozen_sha256',J/'joint_frozen.json'),
        ('joint_development_sha256',J/'joint_development.json'),('joint_input_binding_sha256',J/'joint_input_binding.json')]:
        assert r[field]==t.c.sha(path),field
    g=t.read(J/'global_frozen.json')
    assert g['confirmation_authorized'] is True
    assert g['joint_frozen_sha256']==r['joint_frozen_sha256']
    assert g['confirmation_sources'][t.ROOT.joinpath('runtime_joint.py').relative_to(t.P).as_posix()]==t.c.sha(__file__)
    assert g['files'][t.ROOT.joinpath('joint_runtime_registration.json').relative_to(t.P).as_posix()]==t.c.sha(t.ROOT/'joint_runtime_registration.json')
    for path,digest in g['files'].items():assert t.c.sha(t.P/path)==digest,path
    return r,g

def check_existing(cfg,o,index):
    path=t.ROOT/'runs/forecasts'/cfg['name']/f'{o}.npy'
    if not path.exists():return None
    m=t.read(path.with_suffix('.json'))
    assert m['sha256']==t.c.sha(path) and m['native_sha256']==t.c.sha(t.P/m['native_path'])
    assert m['protocol_sha256']==t.c.sha(t.ROOT/'protocol.json')
    assert m['source_registration_sha256']==t.c.sha(t.ROOT/'source_registration.json')
    assert all(m[key]==value for key,value in index.items())
    return np.load(t.P/m['native_path'],allow_pickle=False)

def run():
    reg,global_frozen=guard()
    assert not (t.ROOT/'runs/model_verification_joint_confirmation.json').exists()
    import torch
    assert metadata.version('toto-2')=='2.0.0'
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);np.random.seed(42);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    start=time.monotonic();model=original.model_load();torch.cuda.synchronize()
    t.write(t.ROOT/'environment_joint_confirmation.json',dict(python=sys.version,
        versions={n:metadata.version(n) for n in ['torch','toto-2','numpy','pandas','scipy']},
        gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,load_seconds=time.monotonic()-start,
        joint_runtime_registration_sha256=t.c.sha(t.ROOT/'joint_runtime_registration.json'),
        global_frozen_sha256=t.c.sha(J/'global_frozen.json'),SDPA='MATH',deterministic=True,TF32=False))
    data=t.c.Data();checks=[]
    for cfg in reg['configurations']:
        for o in reg['origins']:
            x,scale,index=t.inputs(data.values,o,cfg)
            modified=data.values.copy();modified[o:]=1e12
            xx,ss,ii=t.inputs(modified,o,cfg)
            assert np.array_equal(x,xx) and np.array_equal(scale,ss) and ii==index
            existing=check_existing(cfg,o,index)
            native,stats=original.forward(model,x,index['coarse_horizon'])
            point=t.restore_median(native,scale,cfg)
            if existing is None:original.save(o,cfg,native,point,index,stats)
            else:
                np.testing.assert_array_equal(native,existing)
                np.testing.assert_array_equal(point,np.load(t.ROOT/'runs/forecasts'/cfg['name']/f'{o}.npy',allow_pickle=False))
            if o==reg['origins'][0]:
                again,_=original.forward(model,xx,index['coarse_horizon'])
                np.testing.assert_array_equal(native,again)
                np.testing.assert_array_equal(point,t.restore_median(again,ss,cfg))
                checks.append(dict(config=cfg['name'],origin=o,future_mutation_max_error=0.,repeat_max_error=0.))
            meta=t.ROOT/'runs/forecasts'/cfg['name']/f'{o}.json'
            provenance=t.ROOT/'runs/joint_provenance'/cfg['name']/f'{o}.json'
            receipt=dict(source_sha256=t.c.sha(__file__),source_registration_sha256=t.c.sha(t.ROOT/'joint_runtime_registration.json'),
                global_frozen_sha256=t.c.sha(J/'global_frozen.json'),joint_frozen_sha256=t.c.sha(J/'joint_frozen.json'),
                original_forecast_meta=meta.relative_to(t.P).as_posix(),original_forecast_meta_sha256=t.c.sha(meta),
                reused_existing=bool(existing is not None),scored=False)
            if provenance.exists():
                old=t.read(provenance)
                for key,value in receipt.items():
                    if key!='reused_existing':assert old[key]==value,key
            else:t.write(provenance,receipt)
            print('TEMPORAL_JOINT_FORECAST',cfg['name'],o,stats,flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    model=original.model_load()
    for cfg in reg['configurations']:
        o=reg['origins'][0];x,scale,index=t.inputs(data.values,o,cfg)
        native,_=original.forward(model,x,index['coarse_horizon'])
        np.testing.assert_array_equal(native,np.load(t.ROOT/'runs/native'/cfg['name']/f'{o}.npy',allow_pickle=False))
    del model;gc.collect();torch.cuda.empty_cache()
    t.write(t.ROOT/'runs/model_verification_joint_confirmation.json',dict(passed=True,checks=checks,
        reload_configs=[cfg['name'] for cfg in reg['configurations']],reload_max_error=0.,no_scoring=True,
        joint_runtime_registration_sha256=t.c.sha(t.ROOT/'joint_runtime_registration.json'),
        global_frozen_sha256=t.c.sha(J/'global_frozen.json')))
    print('TEMPORAL_JOINT_DONE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','run']);a=p.parse_args();globals()[a.mode]()
