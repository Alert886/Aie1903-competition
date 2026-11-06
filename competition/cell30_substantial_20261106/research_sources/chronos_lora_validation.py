"""Prefix-only Chronos-2 adaptation with frozen controls and separate schedules."""
import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HOME'] = '/ai/aie1903/.cache/huggingface'
from pathlib import Path
import argparse
import gc
import hashlib
import json
import time
import traceback
import random
import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from chronos.chronos2.preprocess import from_list_of_dicts
from transformers import TrainerCallback

BASE = Path('/ai/aie1903')
OLD = BASE / 'work/r83_reconstruction_v1'
OUT = BASE / 'work/cell30_chronos_lora_v1'
WEIGHTS = BASE / 'models/chronos2'
H = 289
PRIMARY = [861, 1150, 1439]
SUPPLEMENTARY = [576, 865, 1154]
ORIGINS = sorted(set([625, *PRIMARY, *SUPPLEMENTARY, 1728]))
SEEDS = [42, 1903]
STEPS = [100, 300]
LEVELS = np.arange(1, 10) / 10
LORA_CONFIG = dict(r=8, lora_alpha=16, target_modules=['self_attention.q', 'self_attention.v', 'self_attention.k', 'self_attention.o', 'output_patch_embedding.output_layer'])

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def clock(dates):
    phase = np.asarray(dates.hour * 60 + dates.minute) * (2 * np.pi / 1440)
    return np.stack([np.sin(phase), np.cos(phase)]).astype('float32')

def training_inputs(values, dates, origin):
    prefix = np.asarray(values[:origin], dtype='float32').copy()
    assert prefix.shape == (origin, 30) and np.isfinite(prefix).all()
    cov = clock(dates[:origin])
    tasks = [dict(target=prefix[:, cell], past_covariates=dict(sin_tod=cov[0], cos_tod=cov[1])) for cell in range(30)]
    return from_list_of_dicts(tasks, prediction_length=H, known_covariates_names=['sin_tod', 'cos_tod'])

def predict(pipeline, values, dates, origin):
    prefix = np.asarray(values[:origin], dtype='float32').copy()
    cov = clock(dates[:origin+H])
    frames, future = [], []
    for cell in range(30):
        frames.append(pd.DataFrame(dict(id=str(cell), timestamp=dates[:origin], target=prefix[:, cell], sin_tod=cov[0,:origin], cos_tod=cov[1,:origin])))
        future.append(pd.DataFrame(dict(id=str(cell), timestamp=dates[origin:origin+H], sin_tod=cov[0,origin:origin+H], cos_tod=cov[1,origin:origin+H])))
    with torch.inference_mode():
        result = pipeline.predict_df(pd.concat(frames), future_df=pd.concat(future), prediction_length=H,
            quantile_levels=LEVELS.tolist(), id_column='id', timestamp_column='timestamp', target='target',
            context_length=2048, batch_size=96, cross_learning=False)
    quantiles = np.stack([result.pivot(index='timestamp', columns='id', values=str(level) if str(level) in result else level)
        .reindex(index=dates[origin:origin+H], columns=[str(c) for c in range(30)]).to_numpy() for level in LEVELS])
    quantiles = np.sort(np.maximum(quantiles.astype(float), 0), axis=0)
    assert quantiles.shape == (9, H, 30) and np.isfinite(quantiles).all()
    return quantiles

class CaptureAdapter(TrainerCallback):
    def __init__(self, folder, capture):
        self.folder, self.capture = folder, set(capture)
        self.losses = []
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        trainable = [(name, p.numel()) for name, p in model.named_parameters() if p.requires_grad]
        assert trainable and all('lora_' in name for name, _ in trainable), 'Unexpected base-weight training'
        count = sum(n for _, n in trainable)
        total = sum(p.numel() for p in model.parameters())
        assert count / total < .02
        write(self.folder / 'trainable_parameters.json', dict(trainable=count, total=total, fraction=count/total, names=[name for name, _ in trainable]))
    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step in self.capture:
            model.peft_config['default'].base_model_name_or_path = str(WEIGHTS)
            folder = self.folder / f'step_{state.global_step}'
            model.save_pretrained(folder, safe_serialization=True)
            print('ADAPTER_SAVED', folder, flush=True)
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            for k in ['loss', 'grad_norm']:
                if k in logs:
                    assert np.isfinite(logs[k]), f'Nonfinite {k}'
            self.losses.append(dict(step=int(state.global_step), **logs))

def fit(base, inputs, folder, seed, steps, capture):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    callback = CaptureAdapter(folder, capture)
    adapted = base.fit(inputs, prediction_length=H, finetune_mode='lora', lora_config=LORA_CONFIG,
        context_length=576, min_past=144, learning_rate=1e-5, num_steps=steps, batch_size=24,
        output_dir=folder / 'trainer', callbacks=[callback], tf32=False, bf16=True,
        seed=seed, data_seed=seed, logging_steps=25 if steps > 2 else 1, disable_tqdm=True,
        report_to='none', dataloader_num_workers=0)
    write(folder / 'training_log.json', callback.losses)
    return adapted

def load_base():
    return Chronos2Pipeline.from_pretrained(WEIGHTS, local_files_only=True, device_map='cuda')

def free():
    gc.collect()
    torch.cuda.empty_cache()

def smoke():
    folder = OUT / 'infrastructure_smoke'
    attempt = 1
    while (folder / f'attempt_{attempt}').exists():
        attempt += 1
    folder = folder / f'attempt_{attempt}'
    folder.mkdir(parents=True)
    dates = pd.date_range('2024-11-30 23:50', periods=625+H, freq='5min')
    rng = np.random.default_rng(42)
    values = np.maximum(1e6 + 2e5*np.sin(np.arange(625)[:,None]/288*2*np.pi) + rng.normal(0,1e4,(625,30)),1)
    base = load_base()
    inputs = training_inputs(values, dates, 625)
    fitted = fit(base, inputs, folder, 42, 2, [1, 2])
    del fitted
    free()
    restored = Chronos2Pipeline.from_pretrained(folder / 'step_2', local_files_only=True, device_map='cuda')
    a = predict(restored, values, dates, 625)
    del restored
    free()
    restored = Chronos2Pipeline.from_pretrained(folder / 'step_2', local_files_only=True, device_map='cuda')
    b = predict(restored, values, dates, 625)
    np.testing.assert_array_equal(a, b)
    changed = np.vstack([values, np.full((H,30),1e12)])
    np.testing.assert_array_equal(b, predict(restored, changed, dates, 625))
    write(folder / 'complete.json', dict(success=True, steps=2, synthetic_data=True, adapter_reload_equal=True, future_mutation_equal=True, peak_memory_bytes=torch.cuda.max_memory_allocated()))
    print('LORA_SMOKE_OK', folder, flush=True)

def register():
    source = OLD / 'competition/portal_routes_20261031/data/cell30/cell_30_train.csv'
    plan = dict(study='Cell30 Chronos-2 LoRA with expanded chronological checks',
        train_data_sha256=sha(source), model_weights_sha256=sha(WEIGHTS / 'model.safetensors'),
        source_sha256=sha(__file__), primary=PRIMARY, supplementary=SUPPLEMENTARY,
        origins=ORIGINS, seeds=SEEDS, step_checkpoints=STEPS, prediction_length=H,
        lora=LORA_CONFIG, learning_rate=1e-5, context_length=576, min_past=144, batch_size=24,
        training='Independent model per prefix/seed; only LoRA weights updated; clock covariates only; default Chronos quantile loss',
        selection='Completed disjoint past primary-origin blocks only; no current-window labels; at least one past block required',
        fusions=['r83_control','frozen05','lora100_05','lora300_05','delta100_25','delta300_25','causal_selected'],
        fusion_details='Direct mixture weight .05; delta mixture R83+.25*clip(FTmedian-frozenmedian,-.1*R83,.1*R83)',
        selector_guard='Both MAE and RMSE improve and maximum five-metric ratio<=1.002 on past blocks; otherwise R83',
        promotion='Selected fusion improves all five pooled primary metrics; improves MAE and RMSE in >=2/3 primary windows; adapted standalone beats frozen on mean metric ratio on supplementary schedule',
        supplemental_limitation='Supplementary windows are disjoint within their schedule, but overlap primary windows; not new independent data',
        history_previously_exposed=True, independent_hidden_test=False, automatic_submission=False)
    if (OUT / 'plan.json').exists():
        assert json.loads((OUT / 'plan.json').read_text()) == plan, 'Registered experiment cannot change'
    else:
        write(OUT / 'plan.json', plan)
    return plan, pd.read_csv(source)

def main():
    torch.set_num_threads(4)
    plan, frame = register()
    values = frame.iloc[:,1:].to_numpy(float)
    dates = pd.date_range(pd.to_datetime(frame.iloc[0,0]), periods=1728+H, freq='5min')
    state_path = OUT / 'execution_state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(completed=[], automatic_submission=False)
    state.pop('error', None)
    state['status'] = 'running'
    write(state_path, state)
    base = load_base()
    for origin in ORIGINS:
        prefix = OUT / f'prefixes/prefix_{origin}.csv'
        if not prefix.exists():
            prefix.parent.mkdir(parents=True, exist_ok=True)
            frame.iloc[:origin].to_csv(prefix, index=False)
        table = pd.read_csv(prefix)
        assert len(table) == origin
        observed = table.iloc[:,1:].to_numpy(float)
        changed = np.vstack([observed, np.full((H,30),1e12)])
        # Verify serialized/prepared training tensors remain prefix-only.
        one, two = training_inputs(observed, dates, origin), training_inputs(changed, dates, origin)
        for left, right in zip(one,two):
            for key in ['context', 'future_covariates']:
                np.testing.assert_array_equal(left[key], right[key])
            assert left['context'].shape[-1] == origin
            assert all(left[key] == right[key] for key in ['n_targets','n_covariates','n_future_covariates'])
        frozen_folder = OUT / f'predictions/{origin}/frozen'
        if not (frozen_folder / 'complete.json').exists():
            state.update(active_origin=origin, active_stage='frozen_prediction')
            write(state_path, state)
            q = predict(base, observed, dates, origin)
            frozen_folder.mkdir(parents=True, exist_ok=True)
            np.save(frozen_folder / 'quantiles.npy', q)
            old = OLD / f'competition/round48_cell30_causal_state_20261104/gpu/foundation/chronos/raw/{origin}/quantiles.npy'
            delta = None
            if old.exists():
                old_q = np.load(old)
                np.testing.assert_allclose(q, old_q, rtol=1e-5, atol=1)
                delta = float(np.max(abs(q-old_q)))
            write(frozen_folder / 'complete.json', dict(origin=origin, input_sha256=sha(prefix), max_observation=origin-1, original_cache_max_absolute_difference=delta))
        for seed in SEEDS:
            tag = f'{origin}/s{seed}'
            run = OUT / f'models/{origin}/s{seed}'
            if tag in state['completed']:
                continue
            state.update(active_origin=origin, active_seed=seed, active_stage='lora_training')
            write(state_path, state)
            attempt = 1
            while (run / f'attempt_{attempt}').exists():
                attempt += 1
            folder = run / f'attempt_{attempt}'
            folder.mkdir(parents=True)
            tick = time.perf_counter()
            fitted = fit(base, one, folder, seed, max(STEPS), STEPS)
            del fitted
            free()
            for steps in STEPS:
                state.update(active_stage=f'adapter_prediction_{steps}')
                write(state_path, state)
                adapter = folder / f'step_{steps}'
                restored = Chronos2Pipeline.from_pretrained(adapter, local_files_only=True, device_map='cuda')
                q = predict(restored, observed, dates, origin)
                np.testing.assert_array_equal(q, predict(restored, changed, dates, origin))
                destination = OUT / f'predictions/{origin}/step{steps}/s{seed}'
                destination.mkdir(parents=True, exist_ok=True)
                np.save(destination / 'quantiles.npy', q)
                write(destination / 'complete.json', dict(origin=origin, seed=seed, steps=steps,
                    input_sha256=sha(prefix), max_training_label=origin-1, adapter=str(adapter.relative_to(OUT)),
                    adapter_sha256=sha(adapter/'adapter_model.safetensors'), future_mutation_equal=True,
                    prediction_sha256=sha(destination/'quantiles.npy'), seconds_since_training_start=time.perf_counter()-tick))
                del restored
                free()
            write(run / 'complete.json', dict(origin=origin, seed=seed, steps=STEPS, attempt=attempt, seconds=time.perf_counter()-tick))
            state['completed'].append(tag)
            write(state_path, state)
            print('LORA_ORIGIN_COMPLETE', tag, 'seconds', time.perf_counter()-tick, flush=True)
    state.update(status='predictions_complete', active_stage=None)
    write(state_path, state)
    print('ALL_LORA_PREDICTIONS_COMPLETE', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    try:
        smoke() if args.smoke else main()
    except Exception:
        if not args.smoke:
            path = OUT / 'execution_state.json'
            state = json.loads(path.read_text()) if path.exists() else {}
            state.update(status='failed', error=traceback.format_exc())
            write(path, state)
        raise
