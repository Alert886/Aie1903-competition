"""Checks causal data access, cache integrity, reproducibility and stage guards."""
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from pilot import HERE, ROOT, Cache, candidate, load_cell217, matured, read, save, sha

plan=read(HERE/"plan.json")
_,_,_,values=load_cell217(ROOT/"data")
cache=Cache(sha(ROOT/"data/cell_217_train.csv"))
checks={}
for origin in [576,864]:
    _,_,times,_=matured(cache,values[:origin],origin)
    assert np.array_equal(times,np.arange(288,origin))
checks["overlap_deduplicated_and_no_future_labels"]=True
stored=np.load(HERE/"run1/tune_predictions.npz",allow_pickle=False)
poisoned=values.copy(); poisoned[576:]=1e30
pred,_=candidate("nonlinear_shared_head",cache,poisoned[:576],576,plan)
np.testing.assert_array_equal(pred,stored["nonlinear_shared_head"])
checks["seed_reproduction_and_future_poison_invariance"]=True
block=stored["block15_shape_proxy"]
base=stored["base"]
np.testing.assert_allclose(block[:288].reshape(96,3,217).sum(1),base[:288].reshape(96,3,217).sum(1),rtol=1e-12)
np.testing.assert_array_equal(block[-1],base[-1])
checks["block_total_conservation_and_last_step"]=True
original_sha="98ae32a61b4e54064b23f91c0c268063a6f083533a07983b1348ff5e29f2abbc"
assert sha(ROOT/"results/cell_217_candidate.csv")==original_sha
checks["incumbent_submission_unchanged"]=True
for stage in ["tune","confirm"]:
    report=read(HERE/f"run1/{stage}.json")
    for path,digest in report["hashes"].items():
        assert sha(path)==digest,path
checks["all_recorded_input_hashes"]=True
audit=subprocess.run([sys.executable,"-X","utf8",str(HERE/"pilot.py"),"audit"],capture_output=True,text=True,encoding="utf-8")
assert audit.returncode!=0 and "Confirmation failed; audit closed" in audit.stderr
assert not (HERE/"run1/audit.json").exists()
checks["failed_confirmation_closes_audit"]=True
with tempfile.TemporaryDirectory() as tmp:
    frozen=read(HERE/"run1/frozen.json")
    frozen["hashes"][str(HERE/"plan.json")]="0"*64
    save(Path(tmp)/"frozen.json",frozen)
    bad=subprocess.run([sys.executable,"-X","utf8",str(HERE/"pilot.py"),"confirm","--out",tmp],capture_output=True,text=True,encoding="utf-8")
    assert bad.returncode!=0 and "AssertionError" in bad.stderr
checks["tampered_frozen_input_rejected"]=True
save(HERE/"verification.json",checks)
print(checks)
