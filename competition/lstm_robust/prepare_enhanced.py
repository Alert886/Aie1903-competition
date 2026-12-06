"""Verify existing enhanced-foundation caches; no re-fitting or parameter selection."""
from pathlib import Path
import sys
import numpy as np
from research.common import ROOT,BASE,write_json,read_json,sha
source=ROOT.parent/'forecast/research_round5_20261012'
out=ROOT/'runs/enhanced';out.mkdir(parents=True,exist_ok=True)
for origin,stage in [(576,'screen'),(864,'confirm'),(1152,'audit'),(1439,None),(1728,None)]:
    path=source/(f'run1/{stage}_predictions.npz' if stage else f'extension/{origin}_predictions.npz')
    record=source/(f'run1/{stage}.json' if stage else f'extension/{origin}.json')
    assert sha(path)==read_json(record)['prediction_sha256']
    with np.load(path) as arrays:
        np.testing.assert_array_equal(arrays['base'],np.load(BASE/f'runs/main/reference/fusion_{origin}.npy'))
        prediction=arrays['best_plus_lora' if stage else 'candidate']
        np.save(out/f'{origin}.npy',prediction)
    write_json(out/f'{origin}.json',{'source':str(path),'source_sha256':sha(path),'report_sha256':sha(record),
        'prediction_sha256':sha(out/f'{origin}.npy'),'baseline_matches_exactly':True,'weight_transferred_without_retuning':True})
print('Verified enhanced caches:',[576,864,1152,1439,1728])
