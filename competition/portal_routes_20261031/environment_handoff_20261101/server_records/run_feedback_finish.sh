set -euo pipefail
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TRACK=cell30
/root/aie1903/.venv_toto/bin/python -u full_context_expert_round.py
/root/aie1903/.venv/bin/python export_feedback_candidates.py
export TRACK=grid273
/root/aie1903/.venv/bin/python verify_feedback_round.py
/root/aie1903/.venv/bin/python robust_lstm_bridge.py
/root/aie1903/.venv_toto/bin/python -u full_context_expert_round.py
/root/aie1903/.venv/bin/python export_feedback_candidates.py
echo FEEDBACK_POST_COMPLETE
