"""No-training precision wrapper experiment on the existing2step adapter."""
import sys,json,inspect,hashlib
from pathlib import Path
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import extract_model_from_parallel,convert_outputs_to_fp32
from peft import AutoPeftModel
from chronos import Chronos2Pipeline
import run_remote as job
HERE=Path(__file__).resolve().parent
OUT=HERE/'diagnostic03'

def main():
    OUT.mkdir(exist_ok=True);sources=OUT/'sources';sources.mkdir(exist_ok=True)
    for name,obj in [('Accelerator_prepare_model',Accelerator.prepare_model),('Accelerator_unwrap_model',Accelerator.unwrap_model),
        ('extract_model_from_parallel',extract_model_from_parallel),('convert_outputs_to_fp32',convert_outputs_to_fp32)]:
        (sources/f'{name}.py').write_text(inspect.getsource(obj),encoding='utf-8')
    torch.set_num_threads(4);torch.manual_seed(1903);np.random.seed(1903);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    adapter=HERE/'smoke/step_2';before=job.sha(adapter/'adapter_model.safetensors')
    h,t,f,meta=job.packet(861)
    model=AutoPeftModel.from_pretrained(str(adapter),device_map='cuda',local_files_only=True,torch_dtype=torch.float32,import_allowlist=['chronos.chronos2.model'])
    pipeline=Chronos2Pipeline(model=model);fp32=job.forecast(pipeline,h,t,f,217)
    accelerator=Accelerator(mixed_precision='bf16');wrapped=accelerator.prepare_model(model,evaluation_mode=True)
    state={'native_amp':accelerator.native_amp,'parameter_dtype':str(next(wrapped.parameters()).dtype),'has_original_forward':hasattr(wrapped,'_original_forward'),
        'wrapped_forward_type':str(type(wrapped.forward)),'wrapped_forward_qualname':getattr(wrapped.forward,'__qualname__',None)}
    pipeline.model=wrapped;bf16=job.forecast(pipeline,h,t,f,217)
    pipeline.model=accelerator.unwrap_model(wrapped,keep_fp32_wrapper=False);unwrapped=job.forecast(pipeline,h,t,f,217)
    assert job.sha(adapter/'adapter_model.safetensors')==before
    pipeline.model=pipeline.model.merge_and_unload();canonical=job.forecast(pipeline,h,t,f,217)
    merged=Chronos2Pipeline.from_pretrained(str(adapter),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
    aa=pipeline.model.state_dict();bb=merged.model.state_dict();state_equal=bool(set(aa)==set(bb) and all(aa[k].dtype==bb[k].dtype and torch.equal(aa[k],bb[k]) for k in aa))
    merged_q=job.forecast(merged,h,t,f,217);del merged;job.free()
    merged=Chronos2Pipeline.from_pretrained(str(adapter),device_map='cuda',local_files_only=True,torch_dtype=torch.float32)
    merged2=job.forecast(merged,h,t,f,217)
    np.savez_compressed(OUT/'prediction_fields.npz',unmerged_FP32=fp32,wrapped_BF16=bf16,unwrapped_FP32=unwrapped,merged_FP32=merged_q,second_merged_FP32=merged2,canonical_merged_FP32=canonical)
    def diff(a,b):return {'max_abs':float(np.max(abs(a-b))),'mean_abs':float(np.mean(abs(a-b))),
        'field_RMS_difference':float(np.sqrt(np.mean((a.astype(float)-b.astype(float))**2))),
        'outside_original_allclose_count':int(np.count_nonzero(abs(a-b)>1+1e-5*abs(b)))}
    original=np.array([1786451.625,1709170.,708314.3125,211544.1875,1669299.375])
    identity=bool(np.array_equal(fp32,unwrapped));replay=bool(np.array_equal(merged_q,merged2));merge_equal=bool(np.allclose(fp32,merged_q,rtol=1e-5,atol=1))
    report={'status':'complete','no_training':True,'FIT_or_official_truth_used':False,'adapter_unchanged_sha256':before,'wrapper_state':state,
        'unmerged_vs_unwrapped_bitwise':identity,'two_merged_reload_bitwise':replay,'unmerged_vs_merged_original_allclose':merge_equal,
        'FP32_unmerged_vs_merged':diff(fp32,merged_q),'BF16_wrapped_vs_merged_FP32':diff(bf16,merged_q),
        'original_failed_first5_match_wrapped_BF16':bool(np.array_equal(original,bf16[0,0,:5])),
        'wrapped_BF16_first5':bf16[0,0,:5].tolist(),'merged_FP32_first5':merged_q[0,0,:5].tolist(),
        'wrapper_root_cause_supported':bool(identity and replay and merge_equal and np.max(abs(bf16-merged_q))>1000),
        'canonical_state_dict_equal':state_equal,'canonical_vs_reload_bitwise':bool(np.array_equal(canonical,merged_q)),
        'canonical_vs_reload':diff(canonical,merged_q),'canonical_path_eligible':bool(identity and replay and state_equal and np.array_equal(canonical,merged_q))}
    job.write(OUT/'TERMINAL.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:job.write(OUT/'TERMINAL.json',{'status':'failed','error':repr(e),'no_training':True});raise
