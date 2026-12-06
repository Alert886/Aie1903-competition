"""Final causal refit; same frozen risk recipe, one additional released daily block."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export

export.verify_banks()
sys.path.insert(0, str(HERE / "crossseries"))
import train_teachers as recipe

assert recipe.ANCHORS == (288, 576, 864)
recipe.ANCHORS = (288, 576, 864, 1152)


def final_guard(n):
    assert n == 1438
    export.guard()


recipe.late_guard = final_guard
recipe.train(1438, "pooled217")
print("FINAL_SAME_RECIPE_REFIT_COMPLETE", flush=True)
