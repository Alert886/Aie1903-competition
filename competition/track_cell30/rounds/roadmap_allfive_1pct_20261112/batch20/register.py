"""Freeze one retained predictor before any new late teacher/output exists."""
import json,hashlib
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
JOINT=HERE.parent/'batch12'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    dest=HERE/'CONTRACT.json'
    if dest.exists():raise FileExistsError(dest)
    assert not (HERE/'postfreeze').exists()
    j=json.loads((JOINT/'selection.json').read_text(encoding='utf-8'))
    assert j['status']=='optimal_inaccurate' and not j['fit_success'] and not j['eligible_before1439']
    contract={'source_selection_sha256':sha(JOINT/'selection.json'),'source_fit_inputs_sha256':sha(JOINT/'fit_inputs.npz'),
        'source_basis_sha256':sha(JOINT/'basis.json'),'weights':j['weights'],
        'original_status':j['status'],'original_trial_remains_failed':True,'no_new_combination_fit':True,
        'new1439_teacher_or_output_exists':False,'revision_sha256':sha(HERE/'PROTOCOL_REVISION.json')}
    source=(JOINT/'late_pipeline.py').read_text(encoding='utf-8')
    old='HERE=Path(__file__).resolve().parent'
    assert source.count(old)==1;source=source.replace(old,old+"\nJOINT=HERE.parent/'batch12'")
    start=source.index('def qualified():');end=source.index('\ndef prepare():',start)
    replacement='''def qualified():
    from common import scores
    contract=read(HERE/'CONTRACT.json');path=JOINT/'selection.json';j=read(path)
    assert digest(path)==contract['source_selection_sha256']
    assert digest(JOINT/'fit_inputs.npz')==contract['source_fit_inputs_sha256']
    assert digest(JOINT/'basis.json')==contract['source_basis_sha256']
    assert digest(HERE/'PROTOCOL_REVISION.json')==contract['revision_sha256']
    beta=np.asarray(contract['weights'],float)
    np.testing.assert_array_equal(beta,np.asarray(j['weights'],float))
    assert beta.shape==(19,) and np.isfinite(beta).all() and abs(beta).max()<=.5
    assert not j['fit_success'] and not j['eligible_before1439'] and j['status']=='optimal_inaccurate'
    with np.load(JOINT/'fit_inputs.npz',allow_pickle=False) as f:
        for o in (861,1150):
            y=f[f'{o}_y'];d=f[f'{o}_d'];delta=d@beta
            parents={name:f[f'{o}_{name}'] for name in ('source','R65','R81')}
            bound=.15*np.minimum.reduce(list(parents.values()))
            assert np.max(abs(delta)/bound)<=1+1e-10
            for name,p in parents.items():
                gain=100*(1-scores(y,p+delta)/scores(y,p))
                assert gain.min()>=(.1 if name=='source' else -1e-10)
    assert not j['late1439_built_or_scored']
    return j,path
'''
    source=source[:start]+replacement+source[end:]
    source=source.replace("HERE/'fit_inputs.npz'","JOINT/'fit_inputs.npz'").replace("HERE/'basis.json'","JOINT/'basis.json'")
    (HERE/'late_pipeline.py').write_text(source,encoding='utf-8')
    contract['source_pipeline_sha256']=sha(JOINT/'late_pipeline.py');contract['new_pipeline_sha256']=sha(HERE/'late_pipeline.py')
    dest.write_text(json.dumps(contract,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    compile(source,str(HERE/'late_pipeline.py'),'exec')
    print('Registered one immutable retained predictor; original numerical failures unchanged; no1439 work executed.')

if __name__=='__main__':main()
