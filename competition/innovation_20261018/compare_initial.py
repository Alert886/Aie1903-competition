"""Direct comparison to the original recipe replayed at matching origins."""
import json,numpy as np
from pathlib import Path
import common as c
ROOT=Path(__file__).resolve().parent
def main():
    item=json.loads((ROOT.parent/'foundation_gate_20261018/runs/confirmation.json').read_text())['candidates'][0]
    ref=ROOT.parent/'lstm_scratch/runs/main/reference';manifest=json.loads((ref/'manifest.json').read_text());d=c.Data()
    assert manifest['data']==d.fingerprint;rows=[]
    for o in c.ALL:
        file=ref/f'fusion_{o}.npy';assert c.sha(file)==manifest['files'][file.name]
        p=ROOT.parent/item['predictions'][str(o)]['path'];assert c.sha(p)==item['predictions'][str(o)]['sha256']
        old=c.metrics(d.values[o:o+289],np.load(file,allow_pickle=False));new=c.metrics(d.values[o:o+289],np.load(p,allow_pickle=False))
        rows.append(dict(origin=o,ratios=[new[k]/old[k] for k in c.METRICS],reference_sha256=c.sha(file),candidate_sha256=c.sha(p)))
    a=np.array([v['ratios'] for v in rows]);out=dict(candidate=item['name'],mean_gain_percent=float(100*(1-a.mean())),
        metric_gain_percent=dict(zip(c.METRICS,(100*(1-a.mean(0))).tolist())),fold_wins=int((a.mean(1)<1).sum()),folds=rows,
        reference_identity=manifest['identity'],reference_recipe=manifest['recipe'],
        note='Directly recomputed against initial aligned recipe. Not sum of historical improvements or proof against old calendar-day submission/hidden tests.')
    c.write_json(ROOT/'cumulative_gate_comparison.json',out);print(out['mean_gain_percent'])
if __name__=='__main__':main()
