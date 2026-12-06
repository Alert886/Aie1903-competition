"""Replay every experiment and document official feedback without fitting it."""
from round13_cell30 import *
from round13_risk_guard import risk_mask

def main():
    d=Data();aa={o:load(o) for o in ALL};rows=read(OUT/'diagnosis.json')['ablations']
    rows += [r for branch in ['protection','refit','risk_guard'] for r in read(OUT/branch/'result.json')['rows']]
    verified=[]
    for row in rows:
        ps={};records={r['origin']:r for r in row.get('records',[])}
        for o,a in aa.items():
            name=row['name']
            if name.startswith('ablation/'):
                p=a['b']-a[row['component']]
            elif name.startswith('protection/fast_'):
                p=a['b']-row['fraction']*protection(d,o,a,row['kind'])*a['fast']
            elif name.startswith('protection/center_'):
                delta=a['b']-a['r06'] if row['component']=='total' else a['fast']+a['slow'];p=(a['b']-row['fraction']*delta.mean(0)).clip(0)
            elif name.startswith('risk_guard/'):
                p=a['b']-row['fraction']*risk_mask(a,row['kind'])*a['risk']
            else:
                rec=records[o]
                if rec.get('fit') is False:p=a['b'].copy()
                else:
                    assert rec['solver']['last_label']<o and all(v['last_label']<o for v in rec['jackknife'])
                    beta=np.array(rec['bag_beta'] if row['bag'] else rec['beta']);assert beta.min()>=-1e-8 and beta.sum()<=.500001
                    p=a['b']+row['shrink']*(a['anchor']+a['z']@beta-a['b'])
            np.testing.assert_allclose(p,np.load(OUT/name/f'prediction_{o}.npy'),rtol=1e-12,atol=1e-8);ps[o]=p
        checked=assess(ps);np.testing.assert_allclose(checked['comparison']['gain_percent'],row['comparison']['gain_percent'],rtol=0,atol=1e-10)
        verified.append(dict(name=row['name'],**checked))
    changed=Data();changed.values[1008:]=1e12
    for kind in ['uniform','high_flow','volatile']:np.testing.assert_array_equal(protection(d,1008,aa[1008],kind),protection(changed,1008,aa[1008],kind))
    pack=mature(d,aa,1008);altered=mature(changed,aa,1008)
    for k in pack:np.testing.assert_array_equal(pack[k],altered[k])
    b1,i1=fit(pack,.02,True);b2,i2=fit(altered,.02,True);np.testing.assert_array_equal(b1,b2)
    eligible=[r for r in verified if r['qualifies'] and r['stable']]
    official_old={'MAE':431089.1040,'RMSE':873616.8858,'MAPE':35.5183,'MAPE_ge_300000':30.7259,'MAPE_ge_1000000':26.4604}
    official_new={'MAE':431151.7570,'RMSE':874661.9891,'MAPE':35.4443,'MAPE_ge_300000':30.6835,'MAPE_ge_1000000':26.4432}
    official_gains={k:100*(1-official_new[k]/official_old[k]) for k in KEYS}
    write(OUT/'official_feedback.json',dict(source='User-provided submission screenshot',file='cell30_FULL_FUSION_ROUND11.csv',submitted_at='2026-11-02 22:15:42 Asia/Shanghai',submission_id='e395ce4b-6ada-4818-b296-0370a874d517',
        round06=official_old,round11=official_new,improvement_percent=official_gains,mean_improvement_percent=float(np.mean(list(official_gains.values()))),metric_wins=3,used_as_training_labels=False))
    write(OUT/'comparison.json',dict(reference='Round11 Cell30 full fusion',rows=verified,qualified_names=[r['name'] for r in eligible],
        recommendation='no_new_candidate' if not eligible else max(eligible,key=lambda r:r['comparison']['gain_percent'])['name'],
        experiments=len(rows),all_predictions_replayed=True,future_inputs_invariant=True,future_refit_invariant=True,
        data=d.fingerprint,source=sha(__file__),exposed_history=True,official_submission=False))
    print('ROUND13',len(rows),'eligible',len(eligible),official_gains,flush=True)

if __name__=='__main__':main()
