"""Before first GPU forecast/score, register exact deterministic bookkeeping adapter."""
from pathlib import Path
import shutil,time,json,hashlib
ROOT=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    assert not (ROOT/'runs/development.json').exists() and not (ROOT/'median_compat_amendment.json').exists()
    archive=ROOT/'archives/pre_median_compat';archive.mkdir(parents=True,exist_ok=True)
    for name in ['protocol.json','source_registration.json','run_sundial.py','register_sources.py']:
        assert not (archive/name).exists();shutil.copy2(ROOT/name,archive/name)
    for name in ['runs/cpu_smoke.json','runs/pre_inference_audit.json','environment_runtime.json']:
        if (ROOT/name).exists():
            (archive/name).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,archive/name)
    text=(ROOT/'run_sundial.py').read_text(encoding='utf-8')
    text=text.replace("    import torch\n    settings();chunks=[]", "    import torch\n    from deterministic_median import DeterministicMedian\n    settings();chunks=[]")
    text=text.replace("with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):", "with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),DeterministicMedian():")
    assert text!=(ROOT/'run_sundial.py').read_text(encoding='utf-8');compile(text,'run_sundial.py','exec');(ROOT/'run_sundial.py').write_text(text,encoding='utf-8')
    source=(ROOT/'register_sources.py').read_text(encoding='utf-8').replace("'download_public.py']","'download_public.py','deterministic_median.py']")
    (ROOT/'register_sources.py').write_text(source,encoding='utf-8')
    official=ROOT/'checkpoint/ts_generation_mixin.py';lines=official.read_text().splitlines();evidence={str(i+1):line.strip() for i,line in enumerate(lines) if 'next_tokens.median' in line or 'return generate_results' in line or 'generate_results = next_tokens' in line}
    record=dict(created_unix=time.time(),reason='Official generation calls CUDA median returning indices, unsupported by strict deterministic PyTorch. Local TorchFunctionMode moves only that bookkeeping median to CPU and returns values/indices to CUDA. Official lower-middle median preserved; final pooled median remains NumPy midpoint.',previous_protocol_sha256=sha(archive/'protocol.json'),previous_source_registration_sha256=sha(archive/'source_registration.json'),adapter_sha256=sha(ROOT/'deterministic_median.py'),no_GPU_forecasts_or_scores_before=True,official_model_code_unchanged=True,experiment_matrix_unchanged=True,numerical_tolerance_not_relaxed=True,official_generation_source_sha256=sha(official),official_call_and_return_lines=evidence,single_patch_argument='config.output_token_lens=[720]; horizon289 is returned in the first generation call. Samples are assigned to generate_results before the median-feedback concatenation and returned sliced; no later patch can depend on feedback.')
    (ROOT/'median_compat_amendment.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    p=json.loads((ROOT/'protocol.json').read_text());p['deterministic_bookkeeping_adapter_sha256']=sha(ROOT/'deterministic_median.py');p['pre_forecast_compat_amendment_sha256']=sha(ROOT/'median_compat_amendment.json')
    (ROOT/'protocol.json').write_text(json.dumps(p,indent=2),encoding='utf-8')
    (ROOT/'source_registration.json').rename(archive/'source_registration.original_active.json')
    for name in ['runs/cpu_smoke.json','environment_runtime.json']:
        if (ROOT/name).exists():(ROOT/name).rename(archive/(Path(name).stem+'.original_active.json'))
    # Download happened before numerical compatibility amendment; model hashes remain fixed.
    source=(ROOT/'register_sources.py').read_text(encoding='utf-8').replace("assert receipt['protocol_sha256']==c.sha(ROOT/'protocol.json')", "assert receipt['protocol_sha256']==json.loads((ROOT/'median_compat_amendment.json').read_text())['previous_protocol_sha256']")
    (ROOT/'register_sources.py').write_text(source,encoding='utf-8')
    print('COMPAT_AMENDMENT',sha(ROOT/'protocol.json'))
if __name__=='__main__':main()
