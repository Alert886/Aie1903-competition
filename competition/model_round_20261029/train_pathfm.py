"""Look up PathFM-300M. The forecasting checkpoint is not on the public Hub."""
from __future__ import annotations

import round_common as rc

CANDIDATES = (
    "amazon/PathFM-300M",
    "amazon-science/PathFM-300M",
    "JiachenYao/PathFM-300M",
    "pathfm/PathFM-300M",
)


def run():
    from huggingface_hub import HfApi

    api = HfApi()
    found = [model.id for model in api.list_models(search="PathFM", limit=40)]
    missing = []
    for repo in CANDIDATES:
        try:
            api.model_info(repo)
        except Exception as exc:
            missing.append({"repo": repo, "error": type(exc).__name__})
    payload = {
        "reason": "no_public_forecasting_checkpoint",
        "search": found,
        "candidates_missing": missing,
        "note": "The PathFM forecasting paper says weights are coming soon. The only Hub hit is genbio-ai/genbio-pathfm, a histopathology model, so it was not used as a traffic forecaster.",
    }
    path = rc.ROOT / "runs" / "pathfm_skip.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rc.write(path, payload)
    print("PATHFM_SKIP", found, flush=True)
    return payload
