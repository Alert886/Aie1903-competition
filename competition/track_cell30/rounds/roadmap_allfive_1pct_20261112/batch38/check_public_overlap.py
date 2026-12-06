"""Reproduce the actual frozen screen-target overlap check without changing the corpus."""
import json,tempfile,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    p=Path(tempfile.gettempdir())/'aie1903-abilene-domain-20261112/public_dataset.npz'
    quality=json.loads((HERE/'PUBLIC_DATA_QUALITY.json').read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==quality['corpus_sha256']
    with np.load(p,allow_pickle=False) as f:x=f['series'];n=int(f['training_end']);origins=f['validation_origins']
    _,inverse=np.unique(x,axis=0,return_inverse=True);training=set(inverse[:n].tolist())
    actual={str(o):int(sum(int(v) in training for v in inverse[o:o+289])) for o in origins}
    assert all(v==0 for v in actual.values())
    recorded=json.loads((HERE/'VALIDATION_TARGET_CHECK.json').read_text())
    assert actual=={o:r['targets_with_any_training_equal144vector'] for o,r in recorded['public_screen_target_population'].items()}
    assert recorded['corpus_sha256']==quality['corpus_sha256']
    print('All6predeclaredtargetblocksdisjoint;rawblockoverlapnoteremainsvalid.',actual)
if __name__=='__main__':main()
