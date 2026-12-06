import sys,shutil,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch01'))
from common import ROOT,read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for o in (861,1150):
        source=HERE.parent/'batch24/inputs'/f'{o}.npz';meta=read(source.with_suffix('.json'));assert sha(source)==meta['input_sha256']
        dest=HERE/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True);shutil.copyfile(source,dest)
        write(dest.with_suffix('.json'),{'origin':o,'max_observation_original':o-1,'input_sha256':sha(dest),
            'plan_sha256':sha(HERE/'PREDECLARED.json'),'future_truth_present':False,'no_new_sunday_access':True,'first30exacttarget':True})
    source=ROOT/'track_cell30/rounds/crossseries_forecast_risk_20261111/bank_chronos/source_identity.json'
    refs=read(source);write(HERE/'source_reference.json',{name:row['sha256'] for name,row in refs.items()})
    print('Two audited217packets copied, priorChronosruntime identities pinned; no newobservations.')
if __name__=='__main__':main()
