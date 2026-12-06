"""One39-column combination; rawpaired increment is isolated before clipping."""
import sys,importlib.util,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'batch01'))
from common import *

OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    dest=OUT/'fit_inputs.npz'
    if dest.exists():raise FileExistsError(dest)
    assert (OUT/'PREDECLARED.json').exists()
    spec=importlib.util.spec_from_file_location('paired_cisco_decoder',OUT.parent/'batch23/evaluate.py');decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
    paths={'old':OUT.parent/'batch12/fit_inputs.npz','entity':OUT.parent/'batch13/fit_heads.npz','spatial':OUT.parent/'batch22/fit_heads.npz'}
    for o in (861,1150):paths[f'cisco{o}']=OUT.parent/'batch24/trained'/f'{o}.npz'
    packed={};counts={};fingerprints={}
    oldnames=read(OUT.parent/'batch12/basis.json')['names']
    names=oldnames+[f'{group}_{metric}' for group in ('entity_direct','child_forecast','cisco_frozen','cisco_raw_paired') for metric in METRICS]
    assert len(names)==39
    with np.load(paths['old'],allow_pickle=False) as old,np.load(paths['entity'],allow_pickle=False) as entity,np.load(paths['spatial'],allow_pickle=False) as spatial:
        for o in (861,1150):
            p=old[f'{o}_source']
            with np.load(paths[f'cisco{o}'],allow_pickle=False) as raw:
                control=decoder.decode(raw['control_quantiles'],raw['control_mean'],raw['levels']).astype(float)
                fitted=decoder.decode(raw['fitted_quantiles'],raw['fitted_mean'],raw['levels']).astype(float)
            pieces=[old[f'{o}_d'],entity[f'{o}_direct'],spatial[f'{o}_own_plus_children'],control-p[...,None],fitted-control]
            raw=np.concatenate(pieces,-1);d=np.clip(raw,-.15*p[...,None],.15*p[...,None])
            np.testing.assert_array_equal(d[...,:19],old[f'{o}_d'])
            with np.load(OUT.parent/'batch23/fit_heads.npz',allow_pickle=False) as check:np.testing.assert_array_equal(d[...,29:34],check[f'{o}_control'])
            if not read(paths[f'cisco{o}'].with_suffix('.json'))['use_head_by_prefix_validation']:assert np.count_nonzero(d[...,34:])==0
            fallback=d.copy();fallback[...,34:]=0
            counts[str(o)]={name:int(np.count_nonzero(raw[...,i]!=d[...,i])) for i,name in enumerate(names)}
            clipped_pair=np.clip(fitted-p[...,None],-.15*p[...,None],.15*p[...,None])-np.clip(control-p[...,None],-.15*p[...,None],.15*p[...,None])
            fingerprints[str(o)]={'raw_increment_vs_difference_of_clipped_heads_max_abs':float(np.max(abs(d[...,34:]-clipped_pair))),
                'nonzero_paired_increment_points':int(np.count_nonzero(d[...,34:]))}
            packed.update({f'{o}_d':d,f'{o}_off':fallback,**{f'{o}_{name}':old[f'{o}_{name}'] for name in ('y','source','R65','R81')}})
    np.savez_compressed(dest,**packed)
    write(OUT/'basis.json',{'names':names,'component_reclip_counts':counts,'paired_increment_diagnostic':fingerprints,
        'only_two_real_FIT_dates':True,'no1439_built':True})
    write(OUT/'input_receipt.json',{'sources':{name:{'path':str(p),'sha256':sha(p)} for name,p in paths.items()},
        'original19_model_still_failed':True,'new_bank_dimensions':39,'plan_sha256':sha(OUT/'PREDECLARED.json')})
    print('Prepared one39direction bank, actualhead-off scenario, no1439.')

if __name__=='__main__':main()
