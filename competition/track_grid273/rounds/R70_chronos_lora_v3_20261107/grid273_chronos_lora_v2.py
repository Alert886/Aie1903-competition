"""Prefix-isolated Grid273 backbone adaptation with raw and log grouped tasks."""

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import argparse
import gc
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from chronos.chronos2.preprocess import from_list_of_dicts
from transformers import TrainerCallback

from experiment import HORIZON, sha, write


LORA = dict(r=8, lora_alpha=16, target_modules=[
    'self_attention.q', 'self_attention.k', 'self_attention.v', 'self_attention.o',
    'output_patch_embedding.output_layer'])
MODEL_SHA = 'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
SEED = 1903


def groups_for(frame, membership, group_size=21):
    group, _ = pd.factorize(membership.set_index('grid_id').loc[frame.columns[1:], 'cell_id'])
    ordered = np.concatenate([np.flatnonzero(group == value) for value in np.unique(group)])
    groups = [ordered[i:i+group_size] for i in range(0, len(ordered), group_size)]
    assert sorted(np.concatenate(groups).tolist()) == list(range(273))
    assert all(len(cells) == group_size for cells in groups)
    return groups


def prepared(values, dates, origin, method, groups, future=False):
    observed = values[:origin].astype('float32', copy=True)
    if method == 'log':
        observed = np.log1p(observed)
    phase = np.asarray(dates.hour * 60 + dates.minute) * (2 * np.pi / 1440)
    clock = np.stack([np.sin(phase), np.cos(phase)]).astype('float32')
    tasks = []
    for cells in groups:
        task = dict(target=observed[:, cells].T.copy(), past_covariates=dict(
            sin_tod=clock[0, :origin], cos_tod=clock[1, :origin]))
        if future:
            task['future_covariates'] = dict(sin_tod=clock[0, origin:origin+HORIZON],
                                             cos_tod=clock[1, origin:origin+HORIZON])
        tasks.append(task)
    pack = from_list_of_dicts(tasks, prediction_length=HORIZON,
                             known_covariates_names=['sin_tod', 'cos_tod'] if not future else None)
    for item, cells in zip(pack, groups):
        assert item['n_targets'] == len(cells) and item['context'].shape[1] == origin
    return pack


def predict(model, values, dates, origin, method, groups):
    tasks = prepared(values, dates, origin, method, groups, future=True)
    with torch.inference_mode():
        output = model.predict(tasks, prediction_length=HORIZON, context_length=2048,
                               batch_size=64, cross_learning=False)
    q = np.empty((21, HORIZON, 273))
    for cells, block in zip(groups, output):
        assert block.shape == (len(cells), 21, HORIZON)
        q[:, :, cells] = block.detach().float().cpu().numpy().transpose(1, 2, 0)
    if method == 'log':
        q = np.expm1(q.clip(-30., 23.))
    q = np.sort(np.maximum(q, 0.), axis=0)
    assert np.isfinite(q).all()
    return q


class SaveAdapters(TrainerCallback):
    def __init__(self, folder, captures, weights):
        self.folder, self.captures, self.weights = folder, set(captures), weights
        self.logs = []

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        trainable = [(name, p.numel()) for name, p in model.named_parameters() if p.requires_grad]
        assert trainable and all('lora_' in name for name, _ in trainable)
        count = sum(n for _, n in trainable)
        assert count < .02 * sum(p.numel() for p in model.parameters())
        write(self.folder / 'trainable.json', dict(parameters=count, names=[k for k, _ in trainable]))

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step in self.captures:
            model.peft_config['default'].base_model_name_or_path = str(self.weights.resolve())
            folder = self.folder / f'step_{state.global_step}'
            model.save_pretrained(folder, safe_serialization=True)
            print('GRID273_ADAPTER_SAVED', folder, flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            for name in ('loss', 'grad_norm'):
                if name in logs:
                    assert np.isfinite(logs[name])
            self.logs.append(dict(step=int(state.global_step), **logs))


def free():
    gc.collect()
    torch.cuda.empty_cache()


def job(args, values, dates, groups, origin, method):
    folder = args.output / str(origin) / method
    folder.mkdir(parents=True)
    captured = sorted(set(i for i in args.checkpoints if i <= args.steps) | {args.steps})
    batch = prepared(values, dates, origin, method, groups)
    changed = np.vstack([values[:origin], np.full((HORIZON, 273), 1e12)])
    other = prepared(changed, dates, origin, method, groups)
    for first, second in zip(batch, other):
        for name in ('context', 'future_covariates'):
            np.testing.assert_array_equal(first[name], second[name])
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    model = Chronos2Pipeline.from_pretrained(args.weights, local_files_only=True, device_map='cuda')
    frozen = predict(model, values, dates, origin, method, groups)
    np.save(folder / 'frozen.npy', frozen)
    callback = SaveAdapters(folder, captured, args.weights)
    adapted = model.fit(batch, prediction_length=HORIZON, finetune_mode='lora', lora_config=LORA,
                        context_length=args.context, min_past=144, learning_rate=args.learning_rate,
                        num_steps=args.steps, batch_size=args.batch_size, output_dir=folder / 'trainer',
                        callbacks=[callback], tf32=False, bf16=True, seed=SEED, data_seed=SEED,
                        logging_steps=20 if args.steps >= 20 else 1, disable_tqdm=True,
                        report_to='none', dataloader_num_workers=0)
    write(folder / 'training_log.json', callback.logs)
    del adapted, model
    free()
    hashes = {'frozen.npy': sha(folder / 'frozen.npy')}
    for step in captured:
        adapter = folder / f'step_{step}'
        model = Chronos2Pipeline.from_pretrained(adapter, local_files_only=True, device_map='cuda')
        quantiles = predict(model, values, dates, origin, method, groups)
        path = folder / f'quantiles_{step}.npy'
        np.save(path, quantiles)
        # Repeating inference with future-label corruption must preserve the output.
        np.testing.assert_array_equal(quantiles, predict(model, changed, dates, origin, method, groups))
        hashes[path.name] = sha(path)
        hashes[f'step_{step}/adapter_model.safetensors'] = sha(adapter / 'adapter_model.safetensors')
        del model
        free()
    write(folder / 'complete.json', dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
          torch=torch.__version__, origin=origin, max_label=origin-1, method=method,
          steps=args.steps, checkpoints=captured, seed=SEED, groups=[g.tolist() for g in groups],
          group_size=args.group_size, context=args.context, learning_rate=args.learning_rate,
          batch_size=args.batch_size,
          weights_sha256=MODEL_SHA, future_mutation_equal=True,
          peak_memory_bytes=torch.cuda.max_memory_allocated(), sha256=hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--origins', nargs='+', type=int, default=[861, 1150])
    parser.add_argument('--methods', nargs='+', choices=('raw', 'log'), default=['raw', 'log'])
    parser.add_argument('--steps', type=int, default=240)
    parser.add_argument('--checkpoints', nargs='+', type=int, default=[80, 240])
    parser.add_argument('--group-size', type=int, choices=(1, 21), default=21)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--context', type=int, default=576)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    args = parser.parse_args()
    assert torch.cuda.is_available() and 'RTX 5090' in torch.cuda.get_device_name()
    torch.set_num_threads(4)
    assert sha(args.weights / 'model.safetensors') == MODEL_SHA
    frame = pd.read_csv(args.data / 'grid_train.csv')
    assert frame.shape == (1728, 274) and all(433 <= o <= 1728 for o in args.origins)
    values = frame.iloc[:, 1:].to_numpy(float)
    dates = pd.date_range(pd.to_datetime(frame.iloc[0, 0]), periods=1728+HORIZON, freq='5min')
    groups = groups_for(frame, pd.read_csv(args.data / 'grid_cell_membership.csv'), args.group_size)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = dict(origins=args.origins, methods=args.methods, steps=args.steps, checkpoints=args.checkpoints,
                lora=LORA, group_size=args.group_size, context=args.context,
                batch_size=args.batch_size, learning_rate=args.learning_rate,
                data_sha256=sha(args.data / 'grid_train.csv'),
                source_sha256=sha(Path(__file__)), base_weights_sha256=MODEL_SHA)
    plan_path = args.output / 'plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == plan
    else:
        write(plan_path, plan)
    for origin in args.origins:
        for method in args.methods:
            job(args, values, dates, groups, origin, method)


if __name__ == '__main__':
    main()
