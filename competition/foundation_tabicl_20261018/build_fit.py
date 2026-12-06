"""Create this experiment's fit implementation from prior metric-tested scaffold."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
def main():
    dest=ROOT/'fit_tabicl.py';assert not dest.exists()
    src=(P/'signed_sundial_20261018/signed.py').read_text(encoding='utf-8')
    src=src.replace('def direction(pub,q):return np.clip(pub/(pub+1e6)*(q-pub),-.5*pub,.5*pub)','def direction(pub,q):return pub/(pub+1e6)*(q-pub)')
    src=src.replace('bounds=[(-upper,upper)]*(k-1)+[(-.005,.005)]','bounds=[(0,upper)]*(k-1)+[(-.005,.005)]')
    src=src.replace('for alpha in [-.6,.6]:','for alpha in [0,.6]:')
    src=src.replace("assert (prediction>=.695*pub-1e-8).all() and (prediction<=1.305*pub+1e-8).all()","assert (prediction>=.395*pub-1e-8).all()")
    src=src.replace("nonnegative_bound='[.695,1.305]*published'","nonnegative_bound='at least .395*published; convex gated expert correction'")
    src=src.replace("row=dict(name=name,structure=structure,excluded=excluded", "row=dict(name=name,structure=structure,family=structure.split('_',1)[0],matched_feature_control=structure.startswith('lightgbm_'),excluded=excluded")
    src=src.replace("expert(structure,o)","expert(structure,o)")
    dest.write_text(src,encoding='utf-8');compile(src,str(dest),'exec');print('FIT_SOURCE_CREATED')
if __name__=='__main__':main()
