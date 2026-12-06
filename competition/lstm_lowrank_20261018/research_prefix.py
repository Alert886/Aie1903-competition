"""CPU proposal evidence: existing experiment scan and original-prefix geometry only."""
import hashlib,json,re,urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
DEV=[720,864,1008];RANKS=[1,2,4,8,16]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def basis(history):
    log=np.log1p(history);mu=log.mean(0);sd=np.maximum(log.std(0),.1);z=(log-mu)/sd
    _,singular,vt=np.linalg.svd(z,full_matrices=False)
    return mu,sd,vt.T,singular,z


def main():
    directories=sorted(p for p in PROJECT.glob('lstm*') if p.is_dir() and p.name not in [ROOT.name,'lstm_hybrid'])
    documents={};code_hits=[];scanned={}
    pattern=re.compile(r'low.?rank|低秩|principal.?component|\bPCA\b|linalg\.(svd|eigh)|factoriz|因子',re.I)
    for directory in directories:
        for path in directory.rglob('*'):
            rel=path.relative_to(directory)
            if not path.is_file() or path.suffix not in ['.py','.md','.json']:continue
            if any(x.startswith('.!!!') for x in rel.parts) or any(x in {'__pycache__','tmp','revisions','records','source_snapshots','prebinding_snapshots'} for x in rel.parts):continue
            document=path.name.lower()=='readme.md' or 'protocol' in path.name.lower()
            if not document and ('runs' in rel.parts or path.suffix!='.py'):continue
            text=path.read_text(encoding='utf-8',errors='replace');name=str(path.relative_to(PROJECT)).replace('\\','/')
            scanned[name]=sha(path)
            if document:documents[name]={'sha256':scanned[name],'characters':len(text),'first_paragraph':text[:500]}
            hits=[{'line':i,'text':line[:260]} for i,line in enumerate(text.splitlines(),1) if pattern.search(line)]
            if hits:code_hits.append({'path':name,'hits':hits})
    data_path=PROJECT/'lstm_scratch/data/cell_217_train.csv'
    if not data_path.exists():data_path=PROJECT/'forecast/data/cell_217_train.csv'
    # This task never loads confirmation targets or any model prediction array.
    frame=pd.read_csv(data_path,nrows=max(DEV));values=frame.iloc[:,1:].to_numpy(dtype=np.float64)
    assert values.shape==(1008,217) and np.isfinite(values).all() and (values>0).all()
    rows=[]
    for end in DEV:
        history=values[end-288:end];mu,sd,u,s,z=basis(history)
        row={'outer_prefix':end,'history_range':[end-288,end],
             'window_level_explained':{str(r):float(np.square(s[:r]).sum()/np.square(s).sum()) for r in RANKS}}
        daily_raw=np.log1p(values[288:end])-np.log1p(values[:end-288])
        daily=(daily_raw-daily_raw.mean(0))/np.maximum(daily_raw.std(0),.1)
        _,ds,_=np.linalg.svd(daily,full_matrices=False)
        row['prefix_daily_change_explained']={str(r):float(np.square(ds[:r]).sum()/np.square(ds).sum()) for r in RANKS}
        row['daily_change_temporal_structure']={}
        for rank in [4,8]:
            aligned_daily=(daily_raw-daily_raw.mean(0))/sd
            projected=aligned_daily@u[:,:rank]@u[:,:rank].T;remainder=aligned_daily-projected
            descriptions={}
            for name,array in [('shared',projected),('orthogonal',remainder)]:
                centered=array-array.mean(0)
                ac={str(lag):float(np.sum(centered[:-lag]*centered[lag:])/np.sqrt(np.square(centered[:-lag]).sum()*np.square(centered[lag:]).sum())) for lag in [1,12,72]}
                descriptions[name]={'autocorrelation':ac,'difference_energy_ratio':float(np.square(np.diff(array,axis=0)).sum()/np.square(array).sum())}
            row['daily_change_temporal_structure'][str(rank)]=descriptions
        # Historical continuation strictly before the DEV cutoff, not a forecast score.
        cutoff=end-144;hm,hs,hu,_,hz=basis(values[cutoff-288:cutoff])
        innovation=(np.log1p(values[cutoff:end])-np.log1p(values[cutoff-288:end-288]))/hs
        row['historical_probe_fit_range']=[cutoff-288,cutoff];row['historical_probe_range']=[cutoff,end]
        row['past_basis_innovation_energy_captured']={str(r):float(np.square(innovation@hu[:,:r]).sum()/np.square(innovation).sum()) for r in RANKS}
        row['past_basis_energy_complement']={str(r):1-row['past_basis_innovation_energy_captured'][str(r)] for r in RANKS}
        # PSD orthogonal projection and causal invariance checks on the feature itself.
        p=hu[:,:8]@hu[:,:8].T;np.testing.assert_allclose(p@p,p,rtol=1e-10,atol=1e-10)
        changed=values.copy();changed[cutoff:]*=19
        _,_,u2,_,_=basis(changed[cutoff-288:cutoff]);other_p=u2[:,:8]@u2[:,:8].T
        np.testing.assert_allclose(p,other_p,rtol=1e-12,atol=1e-12)
        row['projection_prefix_recompute_max_abs_delta']=float(np.max(np.abs(p-other_p)))
        row['projection_idempotent_and_prefix_invariant_at_float64_tolerance']=True;rows.append(row)
    sources=[]
    urls=['https://raw.githubusercontent.com/rajatsen91/deepglo/master/DeepGLO/DeepGLO.py',
          'https://raw.githubusercontent.com/awslabs/gluonts/v0.10.7/src/gluonts/model/deep_factor/_network.py']
    for url in urls:
        content=urllib.request.urlopen(url,timeout=30).read()
        text=content.decode('utf-8');sources.append({'url':url,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest(),
            'relevant_line_numbers':[i for i,line in enumerate(text.splitlines(),1) if re.search(r'factor|embedding|global|local|rank|matmul|batch_dot',line,re.I)][:45]})
    report={'directories':[p.name for p in directories],'scanned_file_count':len(scanned),'scanned_sha256':scanned,
            'readme_protocol_documents':documents,'factorization_keyword_hits':code_hits,'data_sha256':sha(data_path),
            'read_rows':1008,'prediction_caches_read':False,'CONF_read':False,'GPU_used':False,'prefix_geometry':rows,'official_source_reads':sources,
            'scope':'Descriptive original-data evidence only, no model fitting/forecast scoring. In-sample low rank is not proof of predictability.'}
    (ROOT/'research').mkdir(exist_ok=True);(ROOT/'research/evidence.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'directories':len(directories),'scanned_files':len(scanned),'readme_protocols':len(documents),'factorization_hits':code_hits,'geometry':rows,'official_source_bytes':[x['bytes'] for x in sources]},ensure_ascii=False))


if __name__=='__main__':main()
