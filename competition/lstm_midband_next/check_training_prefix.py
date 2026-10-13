"""Exhaustively compare training tensors under post-cutoff perturbation; CPU only."""
import numpy as np
import torch
from midband import ROOT,Data,Bank,Config,write_json,seasonal,runtime,training_scales

runtime();rows=[]
for origin in [576,720,864,1008,1152,1439]:
    original=Data();changed=Data();changed.values[origin:]=changed.values[origin:]*101+37
    cfg=Config();a=Bank(original,origin,cfg,'cpu');b=Bank(changed,origin,cfg,'cpu')
    assert a.origins==b.origins and a.scales==b.scales and training_scales(a)==training_scales(b)
    ids=torch.arange(len(a.origins)-1)
    aa=a.batch(ids);bb=b.batch(ids)
    for key in aa:assert torch.equal(aa[key],bb[key]),(origin,key)
    # Exact same phase at horizon 0 and 288, with no unobserved origin value.
    seasonal_a=seasonal(original.values,origin);seasonal_b=seasonal(changed.values,origin)
    np.testing.assert_array_equal(seasonal_a,seasonal_b)
    np.testing.assert_array_equal(seasonal_a[0],seasonal_a[288])
    rows.append({'origin':origin,'training_windows':len(ids),'all_training_fields_exact':True,
       'normalization_and_loss_scales_exact':True,'all_seasonal_predictions_exact':True,'horizon289_matches_visible_phase0':True})
write_json(ROOT/'runs/training_prefix_checks.json',rows)
print('All training tensors, labels, masks, weights, loss scales, and seasonal features invariant across six origins.')
