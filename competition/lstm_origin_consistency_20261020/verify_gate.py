"""Pre-score source/formula verification; no target labels or metric scores."""
import platform
import sys
import numpy as np
import runner as r
import evaluate_v2 as e

sys.path.insert(0, str(r.PROJECT / "volatility_decision_20261019"))
sys.path.insert(0, str(r.PROJECT / "volatility_gate_20261019"))
import decision
import gated

data = r.acc.Data()
rows = []
for o in r.DEV:
    p = e.load_ref("ungated_bestpure", o)
    old = p * gated.factor(decision.volatility(data.values[:o], o, "cell_block"), p, 3e5, .1, .0045)
    new = e.frozen_gate(data.values[:o], o, p)
    cache = e.load_ref("bestpure", o)
    np.testing.assert_array_equal(old, new)
    rows.append(dict(origin=o, old_vs_v2_exact=True, v2_vs_cache_exact=bool(np.array_equal(new, cache)),
                     cache_max_abs=float(np.max(abs(new-cache))), cache_max_relative=float(np.max(abs(new-cache)/cache))))
result = dict(passed=True, platform=platform.platform(), numpy=np.__version__,
              all_original_functions_exact=True, exact_original_cache=all(x["v2_vs_cache_exact"] for x in rows),
              rows=rows, DEV_scoring=False, CONF_read=False,
              evaluator_sha256=r.sha(r.ROOT / "evaluate_v2.py"), verification_source_sha256=r.sha(__file__),
              authority_source_sha256={str(p.relative_to(r.PROJECT)).replace("\\", "/"):r.sha(p)
                  for p in [r.PROJECT/"volatility_decision_20261019/decision.py",
                            r.PROJECT/"volatility_gate_20261019/gated.py"]})
name = "gate_verification_linux.json" if platform.system() == "Linux" else "gate_verification_local.json"
r.write(r.ROOT / "runs" / name, result)
if platform.system() == "Linux":
    assert result["exact_original_cache"], "Linux canonical baseline must replay exactly before scoring"
print(result)
