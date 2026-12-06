"""Offline Chronos-2 LoRA trial. Preflight is default; --run explicitly trains.

Requires the SAME complete checkpoint used by the frozen reference.
Every fit records trainable parameters, steps, loss, memory and saved adapters.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import importlib.util
import inspect
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from pilot import HERE, ROOT, Cache, baseline, load_cell217, read, row, save, sha


def preflight(model_path, cfg):
    dependencies = ["chronos", "peft", "accelerate", "transformers", "safetensors", "torch"]
    available = {m: importlib.util.find_spec(m) is not None for m in dependencies}
    errors = [f"missing module: {m}" for m, ok in available.items() if not ok]
    weights = list(model_path.rglob("*.safetensors")) if model_path.is_dir() else []
    if not (model_path/"config.json").is_file() or not weights:
        errors.append("complete local Chronos-2 config/checkpoint not available")
    cuda = False
    if available["torch"]:
        import torch
        cuda = torch.cuda.is_available()
        if not cuda:
            errors.append("this interpreter has no available CUDA device")
    fit_signature = None
    if available["chronos"]:
        try:
            from chronos import Chronos2Pipeline
            fit_signature = str(inspect.signature(Chronos2Pipeline.fit))
            if "finetune_mode" not in inspect.signature(Chronos2Pipeline.fit).parameters:
                errors.append("installed Chronos does not expose LoRA fit")
        except Exception as exc:
            errors.append(f"Chronos import failed: {type(exc).__name__}: {exc}")
    horizon = cfg["prediction_length"]
    samples = {str(o): max(0, o-cfg["min_past"]-horizon+1) for o in [576,864,1152,1728]}
    return {"ready":not errors,"blockers":errors,"modules":available,"cuda":cuda,
            "checkpoint":str(model_path),"fit_signature":fit_signature,
            "default_minimum_length":2*horizon,"configured_minimum_length":cfg["min_past"]+horizon,
            "fully_observed_split_positions_per_cell":samples,
            "positions_are_overlapping":True,"training_executed":False,
            "note":"No downloads, package installation, remote login, or full-finetune fallback."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, default=ROOT/"models/chronos-2")
    p.add_argument("--out", type=Path, default=HERE/"lora_run1")
    p.add_argument("--stage", choices=["tune","confirm","audit"], default="tune")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    plan = read(HERE/"plan.json"); cfg = plan["lora"]
    status = preflight(args.model_path, cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out/"preflight.json",status)
    if not args.run:
        print(__import__("json").dumps(status,ensure_ascii=False)); return
    if not status["ready"]:
        raise RuntimeError("Preflight failed: " + "; ".join(status["blockers"]))
    report_path = args.out/f"{args.stage}.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    if args.stage != "tune":
        previous = read(args.out/("tune.json" if args.stage=="confirm" else "confirm.json"))
        if not previous["candidate"]["passes_gate"]:
            raise RuntimeError("Earlier stage failed; progression closed")
        for path, digest in previous["hashes"].items():
            assert sha(path)==digest,path
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from chronos import Chronos2Pipeline
    from transformers import TrainerCallback
    torch.manual_seed(plan["seed"]); np.random.seed(plan["seed"])
    torch.set_num_threads(4)
    if torch.cuda.mem_get_info()[0] < 4*1024**3:
        raise RuntimeError("Insufficient free GPU memory for the pilot")
    sys.path.insert(0,str(ROOT/"research_round3_20260924"))
    from fast_io_exact import prepared_inputs, predict_chronos_exact
    train, _, cols, values = load_cell217(ROOT/"data")
    origin = plan[args.stage+"_origin"]
    history=values[:origin].copy()
    past_ts=pd.DatetimeIndex(train.timestamp[:origin])
    future_ts=pd.date_range(past_ts[-1]+pd.Timedelta(minutes=5),periods=289,freq="5min")
    cache=Cache(sha(ROOT/"data/cell_217_train.csv"))
    expected_weights=cache.manifest["provenance"]["weights"]["chronos"]
    for filename,digest in expected_weights.items():
        if sha(args.model_path/filename)!=digest:
            raise RuntimeError("Checkpoint differs from frozen reference; rebuild a separate complete reference first")
    base,factor_log,*_=baseline(cache,history,origin)
    model=Chronos2Pipeline.from_pretrained(str(args.model_path),device_map="cuda",local_files_only=True)
    model.model.eval()
    fresh=predict_chronos_exact(model,history,past_ts,future_ts).mean(axis=-1)
    np.testing.assert_allclose(fresh,cache.get("chronos",origin),rtol=1e-6,atol=.1,
        err_msg="Fresh inference differs from cache; do not mix runtimes")
    fresh_max_difference=float(np.max(np.abs(fresh-cache.get("chronos",origin))))
    inputs=prepared_inputs(history,past_ts,future_ts)
    for col,prepared in enumerate(inputs):
        assert prepared['context'].shape==(3,origin)
        np.testing.assert_array_equal(prepared['context'][0].numpy(),history[:,col].astype(np.float32))
        assert torch.isnan(prepared['future_covariates'][0]).all()
    versions={m:importlib.metadata.version(m) for m in ["torch","chronos-forecasting","transformers","peft","accelerate"]}
    if args.stage!="tune":
        assert versions==previous["versions"],"runtime changed after selection"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    trace={"logs":[],"steps":0}
    class Deadline(TrainerCallback):
        def on_train_begin(self,args,state,control,model=None,**kwargs):
            trainable={n:p.numel() for n,p in model.named_parameters() if p.requires_grad}
            assert trainable and all('lora_' in n for n in trainable),"Only LoRA weights may train"
            trace['trainable_parameters']=sum(trainable.values())
            trace['total_parameters']=sum(p.numel() for p in model.parameters())
            trace['trainable_names']=list(trainable)
        def on_step_end(self,args,state,control,**kwargs):
            trace['steps']=state.global_step
            if time.perf_counter()-start>300:
                raise TimeoutError("Five-minute pilot budget exceeded; do not score an incomplete fit")
        def on_log(self,args,state,control,logs=None,**kwargs):
            if logs:
                trace['logs'].append({'step':state.global_step,**logs})
                save(args_out/f"{stage}_training_progress.json",trace)
    args_out,stage=args.out,args.stage
    tuned=model.fit(inputs=inputs,prediction_length=289,finetune_mode="lora",
        lora_config={"r":cfg["rank"],"lora_alpha":cfg["alpha"],
                     "target_modules":["self_attention.q","self_attention.v","self_attention.k","self_attention.o","output_patch_embedding.output_layer"]},
        context_length=cfg["context_length"],min_past=cfg["min_past"],learning_rate=cfg["learning_rate"],
        num_steps=cfg["num_steps"],batch_size=cfg["batch_size"],
        output_dir=args.out/f"adapter_{origin}",seed=plan["seed"],data_seed=plan["seed"],
        report_to="none",disable_tqdm=True,logging_steps=20,callbacks=[Deadline()])
    torch.cuda.synchronize()
    training_seconds=time.perf_counter()-start
    assert trace['steps']==cfg['num_steps'],"Incomplete training must not be scored"
    lora_params=[n for n,p in tuned.model.named_parameters() if "lora_" in n]
    assert lora_params,"Refuse fallback to full finetuning"
    trace['post_fit_training_mode']=tuned.model.training
    # fit() returns a module still in training mode; no_grad() does not disable
    # the base model's dropout. Match the production adapter-loading path, which
    # merges LoRA, then explicitly disable all training-only behavior.
    tuned.model.eval()
    tuned.model=tuned.model.merge_and_unload()
    tuned.model.eval()
    assert not any(m.training for m in tuned.model.modules())
    trace['evaluation_mode_verified']=True
    trace['inference_representation']='merged LoRA, eval mode (matches reload)'
    adjusted=predict_chronos_exact(tuned,history,past_ts,future_ts).mean(axis=-1)
    assert np.isfinite(adjusted).all() and np.any(adjusted!=fresh),"Fine-tuning must change predictions"
    factor=np.exp(factor_log[np.arange(origin,origin+289)%288,None])
    branch=.5*(adjusted+cache.get("timesfm",origin))*factor
    pred=(1-cfg["mix_with_reference"])*base+cfg["mix_with_reference"]*branch
    from common import score_flat
    actual=values[origin:origin+289]
    score=row("chronos_lora_mix25",actual,pred,score_flat(actual,base))
    hashes=cache.used|{str(path):sha(path) for path in [Path(__file__),HERE/"plan.json",HERE/"pilot.py",ROOT/"common.py",ROOT/"research_round3_20260924/fast_io_exact.py",ROOT/"research_round3_20260924/fast_io.py"]}
    hashes.update({str(args.model_path/name):digest for name,digest in expected_weights.items()})
    np.savez_compressed(args.out/f"{args.stage}_predictions.npz",base=base,candidate=pred,chronos_tuned=adjusted)
    report={"stage":args.stage,"origin":origin,"reference":score_flat(actual,base),"candidate":score,
            "seconds":time.perf_counter()-start,"versions":versions,"hashes":hashes,
            "training_seconds":training_seconds,"training":trace,
            "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
            "gpu":torch.cuda.get_device_name(),"fresh_baseline_max_abs_difference":fresh_max_difference,
            "adapter_files":{str(p.relative_to(args.out)):sha(p) for p in (args.out/f"adapter_{origin}").rglob('*') if p.is_file()},
            "history_is_exposed":True,"training_executed":True,"submitted":False,"adopted":False}
    save(report_path,report)
    print(__import__("json").dumps({k:report[k] for k in ["stage","origin","candidate","seconds"]}))


if __name__=="__main__":
    main()
