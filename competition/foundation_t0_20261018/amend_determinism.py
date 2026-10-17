"""Numerical correction before any score; retain original protocol/source and predictions."""
from pathlib import Path
import sys,time,json,hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    old=ROOT/'archives/pre_deterministic';assert all((old/f).exists() for f in ['protocol.json','run_t0.py','source_registration.json'])
    assert not (ROOT/'runs/development.json').exists() and not (ROOT/'determinism_amendment.json').exists()
    for name in ['numerical_diagnosis.json','mutation_diagnosis.json']:assert (ROOT/'runs'/name).exists()
    mutation=json.loads((ROOT/'runs/mutation_diagnosis.json').read_text());assert mutation['passed'] and mutation['deterministic_max_error']==0
    p=json.loads((ROOT/'protocol.json').read_text());assert sha(ROOT/'protocol.json')==sha(old/'protocol.json')
    amendment=dict(created_unix=time.time(),reason='Identical calendar inputs yield small nondeterministic CUDA differences; deterministic SDPA MATH pair is byte-identical. No scores read. Original outputs archived, all configs uniformly rerun.',previous_protocol_sha256=sha(old/'protocol.json'),previous_source_registration_sha256=sha(old/'source_registration.json'),previous_runtime_sha256=sha(old/'run_t0.py'),new_runtime_sha256=sha(ROOT/'run_t0.py'),fixed_settings=dict(CUBLAS_WORKSPACE_CONFIG=':4096:8',deterministic_algorithms=True,matmul_TF32=False,cudnn_TF32=False,SDPA_backend='MATH'),unchanged=['model weights','contexts','calendar features','quantiles','search matrix','bounds','objectives','selection'],no_DEV_or_CONF_scores_read=True,numerical_diagnosis_sha256=sha(ROOT/'runs/numerical_diagnosis.json'),mutation_diagnosis_sha256=sha(ROOT/'runs/mutation_diagnosis.json'))
    (ROOT/'determinism_amendment.json').write_text(json.dumps(amendment,indent=2),encoding='utf-8')
    p['numerical_execution']=amendment['fixed_settings'];p['pre_scoring_determinism_amendment_sha256']=sha(ROOT/'determinism_amendment.json')
    (ROOT/'protocol.json').write_text(json.dumps(p,indent=2),encoding='utf-8')
    # Archived exact registration remains. Remove only its active location via rename.
    (ROOT/'source_registration.json').rename(old/'source_registration.original_active.json')
    print('AMENDED',sha(ROOT/'protocol.json'))
if __name__=='__main__':main()
