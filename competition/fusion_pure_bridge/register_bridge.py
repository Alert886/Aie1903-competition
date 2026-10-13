"""Register the bridge protocol before loading independently selected pure-LSTM metadata."""
from pathlib import Path
import hashlib, json, time

ROOT=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out=ROOT/'protocol.json';assert not out.exists()
    upstream=ROOT.parent/'fusion_mean_next/protocol.json'
    known=json.loads(upstream.read_text(encoding='utf-8'))
    protocol={
        'created_unix':time.time(),
        'reason':'Assess complementary predictions from two independently frozen from-scratch LSTMs without changing their model selection or training.',
        'candidate_slots':['independently_frozen_A','independently_frozen_B'],
        'candidate_metadata_status':'Pending DEV-only metadata supplied by root/pure-LSTM agent; no pure-model manifest or predictions have been read for this experiment.',
        'maximum_configurations':8,'load_groups':[3,5],'penalties':[.01,.1],
        'current_reference':'log_quantile40_l15_n150_joint5 seed42',
        'secondary_reference':'fusion_frontier frozen strong baseline',
        'development_origins':[720,864,1008],'confirmation_origins':[576,1152,1439],
        'objective':'Mean five-metric current-relative error plus coefficient mean-square regularization.',
        'formula':'Current prediction plus one pure-LSTM bounded residual with nonnegative load-specific weights, plus five smooth load calibration coefficients. Pure delta clipped to +/-log(1.5) relative to current.',
        'bounds':'Pure branch coefficient [0,.3] for each of 3 load bins or 5 smooth hats; five calibration coefficients [-.04,.04].',
        'constraints':'Every DEV metric mean relative error <= .99999; each fold/metric at most 1.02 relative to both current and strong baselines.',
        'development_eligibility':'At least two of three DEV origin average errors improve; overall mean decreases; prefer all five current-relative metric means improve. If no eligible candidate, save failures and do not advance.',
        'selection':'For each independently frozen pure model choose the eligible configuration with best DEV mean error reduction, ties rounded to 6 decimal percentage points prefer fewer parameters then higher penalty. Freeze at most two distinct predictions; do not combine pure candidates or search their seeds.',
        'confirmation_access':'Do not read pure-model CONF predictions or scores until root grants access AFTER bridge coefficients are frozen. Only one unchanged confirmation pass after authorization.',
        'future_export':'Final-origin forecast only after frozen verification; CSV must be finite nonnegative 289x217 in original target order, never automatically submitted.',
        'preserve_upstream':'No upstream source, weights, frozen selection, training settings or predictions may be altered.',
        'historical_windows_repeatedly_exposed':True,'independent_holdout':False,
        'training_runs_planned':0,'gpu_hours_planned':0,
        'current_and_strong_dev_sha256':{str(o):{k:known['input_sha256']['42'][str(o)][k] for k in ['current','strong']} for o in [720,864,1008]},
        'data_fingerprint':known['data_fingerprint'],'registration_source_sha256':sha(__file__)
    }
    out.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    print('REGISTERED',out,'No pure-model metadata/predictions read.')


if __name__=='__main__':main()
