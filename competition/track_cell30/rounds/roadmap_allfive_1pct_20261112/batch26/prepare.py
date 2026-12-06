"""Reuse audited weekday packets and frozen latent caches only."""
import hashlib,json,shutil
from pathlib import Path

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    for o in (861,1150):
        dest=HERE/'inputs'/f'{o}.json'
        if dest.exists():raise FileExistsError(dest)
        sources={f'{o}.npz':HERE.parent/'batch24/inputs'/f'{o}.npz',
            f'{o}_cache.npz':HERE.parent/'batch24/trained'/f'{o}_training_cache.npz',
            f'{o}_raw.npz':HERE.parent/'batch24/inputs'/f'{o}_target_raw.npz',
            f'{o}_trace.npz':HERE.parent/'batch24/inputs'/f'{o}_target_trace.npz'}
        old=read(HERE.parent/'batch24/inputs'/f'{o}.json')
        assert sha(sources[f'{o}.npz'])==old['input_sha256']
        refs={}
        for name,p in sources.items():
            q=HERE/'inputs'/name;q.parent.mkdir(exist_ok=True);shutil.copyfile(p,q);refs[name]=sha(q)
        dest.write_text(json.dumps({'origin':o,'sources':refs,'maximum_observation_original':o-1,
            'new_sunday_access':False,'evaluation_future_truth_present':False,'plan_sha256':sha(HERE/'PREDECLARED.json')},indent=2),encoding='utf-8')
    for name in ('frozen_core.py','source_reference.json'):shutil.copyfile(HERE.parent/'batch24'/name,HERE/name)
    print('Prepared two existing217prefixes and latent caches; no rawCSV or1439 access.')
if __name__=='__main__':main()
