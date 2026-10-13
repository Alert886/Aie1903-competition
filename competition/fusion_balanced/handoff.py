"""Audit and package the frozen exploratory results; never promote failed candidates."""
import csv, sys, time
from pathlib import Path
import numpy as np
import balanced as b


def main():
    frozen=b.read(b.ROOT/'runs/frozen.json'); confirmation=b.read(b.ROOT/'runs/confirmation.json')
    assert frozen['source_sha256']==b.sha(b.ROOT/'balanced.py')
    assert frozen['protocol_sha256']==b.sha(b.ROOT/'protocol.json')
    assert confirmation['frozen_sha256']==b.sha(b.ROOT/'runs/frozen.json')
    checks=[]; table=[]; data=b.Data()
    for recipe in frozen['selected']:
        name=recipe['name']; all_predictions={}
        for o in b.ALL:
            folder='development' if o in b.DEV else 'confirmation'
            stored=np.load(b.ROOT/f'runs/{folder}/{name}/{o}.npy')
            rebuilt=b.predict(recipe,o)
            difference=float(np.abs(stored-rebuilt).max())
            np.testing.assert_allclose(stored,rebuilt,rtol=1e-12,atol=1e-8)
            checks.append({'name':name,'origin':o,'maximum_reload_difference':difference})
            all_predictions[o]=rebuilt
        calculated=b.report(all_predictions,b.ALL)
        previous=next(r['all_six'] for r in confirmation['results'] if r['name']==name)
        assert calculated==previous
        for row in calculated['folds']:
            for ref in ['baseline','tradeoff']:
                values={'name':name,'origin':row['origin'],'timestamp':str(data.timestamps[row['origin']]),'reference':ref,
                        'wins':row[ref]['wins'],'mean_gain_percent':row[ref]['mean_gain_percent']}
                values.update(dict(zip(b.METRICS,100*(1-np.array(row[ref]['ratios'])))))
                table.append(values)
        final=b.predict(recipe,1728)
        assert final.shape==(289,217) and np.isfinite(final).all() and (final>=0).all()
        path=b.ROOT/f'runs/experimental_final/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True)
        np.save(path,final)
    with (b.ROOT/'runs/metric_gains.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    screen=b.read(b.ROOT/'runs/screen.json')
    status={'status':'No qualified upgrade; all frozen candidates fail the per-origin four-metric fallback.',
        'strict_five_upgrades':0,'four_metric_fallback_upgrades':0,
        'development_configurations':len(screen),'development_dual_five':sum(r['dual_five'] for r in screen),
        'development_baseline_five':sum(r['baseline']['all_five'] for r in screen),
        'fit_cpu_wall_seconds':sum(r['seconds'] for r in screen),'gpu_hours':0,
        'old_default_changed':False,'submission_executed':False,
        'reload_checks':checks,'metric_recalculation_identical':True,
        'warning':'Repeatedly exposed overlapping historical windows. This is exploratory confirmation, not a fresh independent holdout.',
        'references':confirmation['results']}
    b.write(b.ROOT/'runs/handoff.json',status)
    manifest={str(p.relative_to(b.ROOT)):b.sha(p) for p in sorted(b.ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest.json'}
    b.write(b.ROOT/'manifest.json',manifest)
    print('HANDOFF',status['status'],len(manifest),'files')


if __name__=='__main__':main()
