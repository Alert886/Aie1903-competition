"""Serialize the bounded proposal; this does not grant GPU or register a runner."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    configs=[{'name':'none','kind':'none','strength':0.,'rank':8,'diagnostic_only':True}]
    configs += [{'name':f'{kind}_{str(strength).replace(".","p")}','kind':kind,'strength':strength,'rank':8,'diagnostic_only':kind=='isotropic'} for kind in ['isotropic','orthogonal'] for strength in [.03,.3]]
    p={'status':'CPU prototype and bounded proposal; full runner/source registration pending; GPU not authorized',
       'mechanism':'Past-window spatial orthogonal residual energy regularization; no hard output projection or new network capacity',
       'development':[720,864,1008],'confirmation':[576,1152,1439],'seeds':[42,1903,2026],
       'configs':configs,'fixed_optimizer_checkpoints':[100,600],'new_training_jobs':45,
       'eligible_three_seed_mean_candidates':4,'diagnostic_three_seed_mean_rows':6,
       'architecture':'Unchanged lstm_accuracy_next normal Model; width128,patch12,lookback288,prior.5,peers=True,multiscale=True,metric_weight3,dropout.1',
       'optimization':'Fresh random initialization per config/seed/fold, AdamW lr1e-4 weight_decay.01,gradient_clip1,4windows/step,FP32; same initialization/window sampler/dropout RNG across all matched arms',
       'basis':'Each sample uses only its own preceding288 raw rows; C-contiguous float64 log1p, per-cell window mean/std withstd floor.1; rank8 right singular vectors. No fold-label fitted PCA. Cache by raw-window byte SHA,rank,source andcolumn order; save cache metadata and factors.',
       'residual':'R=(normal_location-original_prior_center)/past_window_log_std, dimensionless. center remains original .5 seasonal+.5 window level. Distribution sigma and inference point conversion unchanged.',
       'orthogonal_penalty':'sum(weight*||R-U(U^T R)||²)/((217-8)*sum(weight)); isotropic=sum(weight*||R||²)/(217*sum(weight)); weights are old visible-label mask times horizon-coverage weights',
       'objective':'Exact original objective when lambda0; otherwise old objective+lambda*registered penalty. All217-dimensional outputs retained. No labels or external predictions determine U.',
       'selection':'Only the4 orthogonal/checkpoint three-seed means may qualify. Against bestpure: overall ratio<1-1e-8,>=4 improved metric means,>=2/3 improved window means,all foldmetric ratios<=1.02+1e-8. Prefer5means then loweroverall,worstmetric,fewersteps,lexicalid. Freeze at most1; zero/isotropic controls diagnostic only.',
       'selection_reference':'lstm_refine_20261018/runs/cache_final/head09_alpha0p25',
       'secondary_pure_reference':'lstm_accuracy_next/runs/final/ensemble/equal_average',
       'external_model_predictions':'Forbidden in training and selection; optional hybrid gap only in isolated evaluation after pure freeze',
       'stop':'Empty freeze stops with no CONF. Nonempty freeze reported to root before any CONF/1728. No post-result ranks/lambdas/steps/seed weights/cell switching.',
       'gpu_stage_cap_seconds':1800,'estimated_gpu_minutes':[6,12],'GPU_authorized':False,
       'evidence_sha256':sha(ROOT/'research/evidence.json'),'proposal_sha256':sha(ROOT/'proposal.md'),
       'cpu_geometry_sha256':sha(ROOT/'research/cpu_geometry_checks.json'),
       'sources':[{'paper':'https://proceedings.mlr.press/v97/wang19k.html','official_code':'https://raw.githubusercontent.com/awslabs/gluonts/v0.10.7/src/gluonts/model/deep_factor/_network.py'},
                  {'paper':'https://arxiv.org/abs/1905.03806','official_code':'https://github.com/rajatsen91/deepglo'}],
       'claims':'Established PCA/subspace-regularization ideas adapted to own LSTM, not a novel algorithm or complete DeepFactors/DeepGLO replication. Shared autocorrelation and in-sample rank are descriptive, not guaranteed future accuracy.',
       'pending_before_scoring':['Full implementation andsource hash lock','Matched CPU LSTM zero-lambda/gradient checks','Visible seasonal289 boundary','Cache/weight reload verification','Parent GPU allocation']}
    (ROOT/'protocol_draft.json').write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'protocol_draft_sha256':sha(ROOT/'protocol_draft.json'),'candidate_count':4,'diagnostic_rows':6,'GPU_authorized':False}))


if __name__=='__main__':main()
