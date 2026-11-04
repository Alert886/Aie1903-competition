"""CPU replay of the frozen gate against archived expert outputs; no submission."""
from round09_gate import *
from round09_select import prediction

def main():
    d=Data();selection=read(OUT/'composition.json')['best'];assert selection and selection['all_five']
    records=read(OUT/'constrained_robust_minimax/result.json')['records'];by_o={r['origin']:r for r in records}
    ps={};checks=[]
    for o in ALL:
        a=load(o);rec=by_o[o];base=a['b']
        if o==576:robust=base.copy()
        else:
            beta=np.array(rec['beta']);assert rec['last_fit_label']<o and rec['feasible']
            assert beta[6:].sum()<=.750001 and (beta[:6]>=-1.000001).all() and (beta[:6]<=2.000001).all()
            robust=base+(correction_basis(a)*beta).sum(-1)
            prior=[s for s in ORIGINS if s<o];max_lead=max(min(289,o-s) for s in prior)
            robust[max_lead:]=base[max_lead:];robust=robust.clip(0)
            # Reproduce the saved shrink1 arithmetic, including rounding.
            robust=base+1*(robust-base)
        saved_robust=np.load(OUT/'constrained_robust_minimax/shrink1'/f'prediction_{o}.npy')
        np.testing.assert_allclose(robust,saved_robust,rtol=1e-13,atol=1e-9)
        p=prediction(a,robust,selection['config']);saved=np.load(OUT/'selected'/f'prediction_{o}.npy')
        np.testing.assert_allclose(p,saved,rtol=1e-13,atol=1e-9)
        assert p.shape==(289,273) and np.isfinite(p).all() and (p>=0).all();ps[o]=p
        checks.append(dict(origin=o,coefficient_replay_close=True,max_absolute_difference=float(abs(p-saved).max()),
            cross_platform_tolerance=dict(rtol=1e-13,atol=1e-9),nonnegative=True,last_fit_label=rec.get('last_fit_label')))
    recomputed=assess(ps);np.testing.assert_allclose(recomputed['comparison']['gain_percent'],selection['comparison']['gain_percent'],rtol=0,atol=1e-10)
    target=OUT/'submissions';target.mkdir(exist_ok=True);path=target/'grid273_FUSION_TOTO_RISK_GATE_ROUND09.csv';csv(d,ps[1728],path)
    frame=pd.read_csv(path);assert frame.shape==(289,274) and frame.columns.tolist()==['timestamp',*d.columns]
    assert pd.DatetimeIndex(pd.to_datetime(frame.timestamp)).equals(d.timestamps[1728:])
    np.testing.assert_allclose(frame[d.columns].to_numpy(),ps[1728],rtol=1e-12,atol=1e-8)
    write(OUT/'export.json',dict(file=path.name,sha256=sha(path),selection=selection['config'],comparison=recomputed['comparison'],checks=checks,
        csv_validation=True,official_score=None,official_goal_achieved=False,exposed_history=True,source=sha(__file__)))
    print('EXPORT09',path,sha(path),recomputed['comparison'],flush=True)

if __name__=='__main__':main()
