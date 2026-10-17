"""Recompute the frozen historical decision and produce teammate-facing evidence."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
import joint
c=joint.c;ROOT=joint.ROOT
def main():
    f=joint.frozen();audit=joint.read(ROOT/'joint/audit.json');d=c.Data();rows=[];ablations=[]
    for a in audit:
        i=a['candidate'];co=np.array(a['recipe']['coefficients']);folder=ROOT/f'joint/candidate_{i}'
        p={o:np.load(folder/f'{o}.npy',allow_pickle=False) for o in c.ALL+[1728]}
        assert all(c.sha(folder/f'{o}.npy')==a['predictions'][str(o)] for o in p)
        assert np.allclose([v['ratios'] for v in c.report(p,c.ALL)['folds']],[v['ratios'] for v in a['all']['folds']])
        frame=pd.DataFrame(p[1728],columns=d.columns);frame.insert(0,'timestamp',d.timestamps[1728:])
        assert frame.shape==(289,218) and not frame.isna().any().any()
        frame.to_csv(folder/'candidate.csv',index=False,float_format='%.10f')
        rows.append(dict(candidate=i,dev_gain=a['recipe']['report']['mean_gain_percent'],confirmation_gain=a['confirmation']['mean_gain_percent'],
                         overall_gain=a['all']['mean_gain_percent'],metric_wins=a['all']['metric_wins'],fold_wins=a['all']['fold_wins'],
                         worst_deterioration=a['all']['worst_single_deterioration_percent'],eligible=a['all']['eligible'],**a['all']['metric_gain_percent']))
        for family in joint.FAMILIES:
            removed={o:p[o].copy() for o in c.ALL}
            for e,w in zip(f['experts'],co[:-1]):
                if e['family']==family and w!=0:
                    for o in c.ALL:removed[o]-=w*(joint.prediction(e,o)-c.current(o))
            ablations.append(dict(candidate=i,remove=family,report=c.report(removed,c.ALL)))
        ablations.append(dict(candidate=i,remove='all new models; retain calibration',report=c.report({o:c.current(o)*(1+co[-1]) for o in c.ALL},c.ALL)))
    pd.DataFrame(rows).to_csv(ROOT/'comparison.csv',index=False)
    joint.write(ROOT/'joint/ablations.json',ablations)
    eligible=[r for r in rows if r['eligible']]
    preferred=[r for r in eligible if r['metric_wins']==5]
    selected=max(preferred or eligible,key=lambda r:r['overall_gain']) if eligible else None
    decision=dict(selected=selected,baseline_retained=selected is None,candidates=rows,
        frozen_sha256=c.sha(ROOT/'joint/frozen.json'),audit_sha256=c.sha(ROOT/'joint/audit.json'),
        limitation='Six historical windows overlap and have been repeatedly explored. Winner among two frozen candidates is historical selection, not blind/independent validation. No official test labels or ranking are available.',
        submission='Not automatically submitted.',pure_branch='No pure LSTM upgrade; ridge and trajectory retrieval failed. New foundation-model predictions do not enter pure training.')
    joint.write(ROOT/'delivery_selection.json',decision)
    print(json.dumps(decision,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
