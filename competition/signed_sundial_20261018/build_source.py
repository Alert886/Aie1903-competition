"""Generate experiment-local signed model from fixed audited predecessor."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
text=(P/'foundation_timemoe_20261018/fit_timemoe.py').read_text(encoding='utf-8')
text=text.replace('Eight fixed Time-MoE point experts','Eight fixed Sundial experts with capped signed correction').replace('import run_timemoe as runtime','import support as runtime')
text=text.replace("STRUCTURES=[r['name'] for r in read(ROOT/'protocol.json')['configs']]","STRUCTURES=read(ROOT/'protocol.json')['structures']")
start=text.index('def guard():');end=text.index('\nclass Score',start)
text=text[:start]+'''def guard():return runtime.guard()
def expert(structure,o):return runtime.expert(structure,o)
def direction(pub,q):return np.clip(pub/(pub+1e6)*(q-pub),-.5*pub,.5*pub)
def design(o,structure,control=False):
    pub=shared.array(G,o)
    return (pub,pub[...,None]) if control else (pub,np.stack([direction(pub,expert(structure,o)),pub],axis=-1))
''' +text[end:]
text=text.replace("1-v['published'].mean(0)[protected]",".9999-v['published'].mean(0)[protected]")
text=text.replace("bounds=[(0,upper)]*(k-1)+[(-.005,.005)]","bounds=[(-upper,upper)]*(k-1)+[(-.005,.005)]")
text=text.replace("assert (pub+d@np.array([.6,-.005])>=.395*pub-1e-8).all()","\n            for alpha in [-.6,.6]:\n                for cal in [-.005,.005]:\n                    prediction=pub+d@np.array([alpha,cal]);assert (prediction>=.695*pub-1e-8).all() and (prediction<=1.305*pub+1e-8).all()")
text=text.replace("nonnegative_bound='.395*published'","nonnegative_bound='[.695,1.305]*published'")
# Frozen() additionally hashes the original source graph, so no other task's mutable state is imported.
path=ROOT/'signed.py';assert not path.exists();compile(text,str(path),'exec');path.write_text(text,encoding='utf-8')
print('SOURCE_GENERATED')
