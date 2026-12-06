"""Prepare an independent clipped-formula and metric audit without fitting."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
t=(P/'foundation_timemoe_20261018/audit_timemoe.py').read_text(encoding='utf-8').replace('import fit_timemoe as f','import signed as f')
t=t.replace("q=np.load(f.ROOT/'runs/forecasts'/row['structure']/f'{o}.npy',allow_pickle=False)","q=f.expert(row['structure'],o)")
t=t.replace("coef[0]*(pub/(pub+1e6)*(q-pub))","coef[0]*np.clip(pub/(pub+1e6)*(q-pub),-.5*pub,.5*pub)")
start=t.index('def check_restoration(');end=t.index('\ndef main()',start)
t=t[:start]+'''def check_restoration(origins,data):
    records=[]
    for structure in f.STRUCTURES:
        for o in origins:
            point=f.expert(structure,o);assert point.shape==(289,217)
            records.append(dict(structure=structure,origin=o,source_point_sha256=f.c.sha(f.PROJECT/'foundation_sundial_20261018/runs/forecasts'/structure/f'{o}.npy'),old_sampling_audit_bound_by_protocol=True))
    return records
''' +t[end:]
t=t.replace("(1-ratios['published'].mean(0)[protected])","(.9999-ratios['published'].mean(0)[protected])")
t=t.replace("f.write(f.ROOT/'runs/independent_audit.json',dict(","f.write(f.ROOT/'runs/independent_audit.json',dict(selection_addendum_sha256=f.c.sha(f.ROOT/'selection_addendum.json'),")
t=t.replace("if frozen['selected']:","if frozen['selected'] and (f.ROOT/'runs/confirmation.json').exists():")
t=t.replace("    f.write(f.ROOT/'runs/independent_audit.json',dict(","    pending=bool(frozen['selected'] and not (f.ROOT/'runs/confirmation.json').exists())\n    f.write(f.ROOT/'runs'/('development_audit.json' if pending else 'independent_audit.json'),dict(confirmation_pending=pending,")
path=ROOT/'audit_signed.py';assert not path.exists();compile(t,str(path),'exec');path.write_text(t,encoding='utf-8');print('AUDIT_BUILT')
