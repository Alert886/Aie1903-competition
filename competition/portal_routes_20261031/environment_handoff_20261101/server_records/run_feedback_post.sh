set -euo pipefail
while kill -0 3670 2>/dev/null; do sleep 5; done
grep -q SCORE_GUIDED_COMPLETE /root/aie1903/score_guided.log
cd /root/aie1903/portal_routes_20261031
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for TRACK in cell30 grid273; do
 export TRACK
 /root/aie1903/.venv/bin/python verify_feedback_round.py
 /root/aie1903/.venv/bin/python robust_lstm_bridge.py
 /root/aie1903/.venv_toto/bin/python -u full_context_expert_round.py
 /root/aie1903/.venv/bin/python export_feedback_candidates.py
done
echo FEEDBACK_POST_COMPLETE
