"""Check causal raw inputs and seasonality across every registered origin."""
from shapelevel import *
runtime();data=Data();rows=[]
for o in [576,720,864,1008,1152,1439,1728]:
    other=Data();other.values[o:]*=101
    for cfg in configurations():
        a=components(data.values,o,cfg);b=components(other.values,o,cfg)
        for left,right in zip(a,b):np.testing.assert_array_equal(left,right)
        np.testing.assert_array_equal(a[3][0],a[3][288])
        assert abs(a[0].mean(0)).max()<1e-10
    cfg=Config(anchor='shrunk',expert='gate',smoothing=13)
    a=Bank(data,o,cfg,'cpu');b=Bank(other,o,cfg,'cpu')
    for key in ['z','mu','sd','globalstats','profile','deseason','level','anchor','level_features','rawscale']:
        torch.testing.assert_close(getattr(a,key),getattr(b,key),rtol=0,atol=0)
    assert a.scales==b.scales
    rows.append({'origin':o,'components_all18_prefix_exact':True,'all_training_features_prefix_exact':True,'scales_prefix_exact':True,'horizon289_past_phase0':True})
write_json(ROOT/'runs/prefix_all.json',rows);print('All seven origins passed prefix checks.')
