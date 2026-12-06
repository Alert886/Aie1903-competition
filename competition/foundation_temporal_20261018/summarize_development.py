"""Post-freeze explanation of the registered native controls and zero corrections."""
import sys
sys.dont_write_bytecode=True
import numpy as np
import temporal as t
from fit import Score

def main():
    t.guard();f=t.read(t.ROOT/'runs/frozen.json');dev=t.read(t.ROOT/'runs/development.json')
    audit=t.read(t.ROOT/'runs/independent_development_audit.json');assert audit['passed']
    data=t.c.Data();native=[]
    for name in [v['name'] for v in t.configs()]+['raw5_control']:
        score=Score(name);_,grads=score.calc(np.zeros(2));ratios=[]
        for o in t.c.DEV:
            q,k=t.expert(name,o);g=t.array(t.G,o);p=g.copy();p[:288]=np.repeat(q,k,axis=0)
            y=data.values[o:o+289];base=t.c.metrics(y,g);actual=t.c.metrics(y,p)
            ratios.append([actual[key]/base[key] for key in t.c.METRICS])
        ratios=np.array(ratios)
        native.append(dict(name=name,constant_block_diagnostic_only=True,
            published_mean_gain_percent=float(100*(1-ratios.mean())),
            published_metric_gain_percent=dict(zip(t.c.METRICS,(100*(1-ratios.mean(0))).tolist())),
            zero_strength_published_ratio_gradient=dict(zip(t.c.METRICS,grads['published'].mean(0)[:,0].tolist()))))
    rows=dev['candidates']+dev['controls']
    t.write(t.ROOT/'development_summary.json',dict(
        frozen_sha256=t.c.sha(t.ROOT/'runs/frozen.json'),
        independent_audit_sha256=t.c.sha(t.ROOT/'runs/independent_development_audit.json'),
        summary_source_sha256=t.c.sha(__file__),native_development_predictions=21,
        expert_fits=48,calibration_fits=6,selected=[r['name'] for r in f['selected']],
        actual_user_eligible_count=sum(r['published']['eligible'] and r['target']['eligible'] for r in dev['candidates']),
        maximum_absolute_coefficient=float(max(abs(v) for row in rows for v in row['coefficients'])),
        own_confirmation_evaluated=False,own_final_candidate_generated=False,
        native_diagnostics=native,
        conclusion='All54single-direction/control fits shrink to the unchanged published forecast; no individual temporal/context candidate qualifies. This is not evidence that every joint combination is useless. A separate parent-owned, pre-CONF-frozen multi-direction study may request these same raw experts.',
        accuracy_claim='No new improvement and no1percent achievement from this branch.',
        execution_note='The first source guard failed before GPU because a registered old replay helper was absent remotely; copied the exact already-registered file, retained failure log, reran without changing any source/protocol/configuration.',
        no_new_CONF_score_read=True,not_blind=True))
    print('DEVELOPMENT_SUMMARY_WRITTEN',flush=True)

if __name__=='__main__':main()
