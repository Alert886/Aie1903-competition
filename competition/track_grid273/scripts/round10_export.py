"""Replay frozen specialist and full fusion. Never submit to the portal."""
from round10_joint_tail import blend
from round10_toto_tail import *
from round09_gate import correction_basis

def main():
    d=Data();frozen=read(OUT/'frozen_selection.json');assert d.fingerprint==frozen['data']
    cfg=frozen['specialist']['definition']['decoder'];special={};full={};checks=[]
    selected=frozen['full'];folder=OUT/selected['directory'];records={r['origin']:r for r in read(folder/'result.json')['records']}
    for o in ALL:
        step=250 if o<1008 else 1500;members=[]
        for seed in frozen['seeds']:
            run=OUT/f'lstm/floor_exp/s{seed}/{o}';assert read(run/'complete.json')['reload_exact']
            assert read(run/'complete.json')['data']==d.fingerprint
            members.append(np.load(run/f'prediction{step}.npy'))
        lstm=np.exp(np.log(np.stack(members)).mean(0));a=load(o)
        tail=decide(*parameters(a['q'],'positive_fit'),cfg['scale'],cfg['bias'])
        p=blend(lstm,tail,cfg['up'],cfg['down']);cached=np.load(OUT/'candidates'/frozen['specialist']['name']/f'prediction_{o}.npy')
        np.testing.assert_allclose(p,cached,rtol=1e-12,atol=1e-8);special[o]=p
        b=np.load(ROOT.parent/'round09_20261102/selected'/f'prediction_{o}.npy');a['b']=b;a['m']=p
        expert=np.load(OUT/f"risk_decoder/mult{selected['multiplier']}"/f'expert_{o}.npy')
        a['delta']=np.clip(expert-b,-.1*b,.1*b);record=records[o]
        if o==576:raw=b.copy()
        else:
            assert record['last_fit_label']<o and record['feasible']
            beta=np.array(record['beta']);assert beta[6:].sum()<=.750001
            raw=b+(correction_basis(a)*beta).sum(-1)
            supported=max(min(289,o-s) for s in ORIGINS if s<o);raw[supported:]=b[supported:];raw=raw.clip(0)
        p_full=b+selected['shrink']*(raw-b)
        cached_full=np.load(folder/f"shrink{selected['shrink']}"/f'prediction_{o}.npy')
        np.testing.assert_allclose(p_full,cached_full,rtol=1e-12,atol=1e-8)
        full[o]=p_full.clip(frozen['positive_floor'])
        checks.append(dict(origin=o,specialist_replay=True,gate_replay=True,last_fit_label=record.get('last_fit_label'),
            max_specialist_difference=float(abs(p-cached).max()),max_gate_difference=float(abs(p_full-cached_full).max())))
    target=OUT/'submissions';target.mkdir(exist_ok=True);entries=[]
    for label,ps,name in [('specialist',special,'grid273_MAPE_TOTO_TAIL_ROUND10.csv'),('full',full,'grid273_FULL_FUSION_ROUND10.csv')]:
        path=target/name;csv(d,ps[1728],path);frame=pd.read_csv(path)
        assert frame.shape==(289,274) and frame.columns.tolist()==['timestamp',*d.columns]
        assert pd.DatetimeIndex(pd.to_datetime(frame.timestamp)).equals(d.timestamps[1728:])
        values=frame[d.columns].to_numpy();assert np.isfinite(values).all() and (values>=1).all()
        np.testing.assert_allclose(values,ps[1728],rtol=1e-12,atol=1e-8)
        scores=[evaluate(d,o,ps[o]) for o in ORIGINS]
        refs=[evaluate(d,o,load(o)['m']) if label=='specialist' else evaluate(d,o,np.load(ROOT.parent/'round09_20261102/selected'/f'prediction_{o}.npy')) for o in ORIGINS]
        c=compare(scores,refs);assert c['metric_wins']==5 and qualifies(c,6)
        entry=dict(label=label,file=name,sha256=sha(path),reference='Round08 MAPE specialist' if label=='specialist' else 'Round09 full fusion',comparison=c,scores=scores,
            mean_metrics={k:float(np.mean([s[k] for s in scores])) for k in KEYS},official_score=None)
        if label=='full':entry['vs_round06']=compare(scores,[evaluate(d,o,load(o)['b']) for o in ORIGINS])
        entries.append(entry);out=OUT/'selected'/label;out.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(out/f'prediction_{o}.npy',p)
    write(OUT/'export.json',dict(entries=entries,checks=checks,csv_validation=True,exposed_history=True,official_goal_achieved=False,source=sha(__file__)))
    print('EXPORT10',[(r['label'],r['sha256'],r['comparison']) for r in entries],flush=True)

if __name__=='__main__':main()
