"""Evaluate the immutable Trial20 lock after repairing its list-only abs check.

The original study and selection remain byte-identical. NumPy abs agrees with
array.__abs__ in the existing forecast checks and additionally accepts the JSON
weight list. No optimizer or training function is called from this entry point.
"""

import numpy as np
import study

if __name__=="__main__":
    repair=study.core.read(study.HERE/"EVALUATION_REPAIR.json")
    assert repair["original_study_sha256"]==study.core.sha(study.HERE/"study.py")
    assert repair["frozen_selection_sha256"]==study.core.sha(study.HERE/"selection.json")
    assert repair["adapter_sha256"]==study.core.sha(study.HERE/"evaluate_frozen.py")
    lock=study.core.read(study.HERE/"selection.json")
    assert lock["identity"]==study.identity()
    study.abs=np.abs
    study.evaluate()
