"""Fixed, small LSTM study. Run each TRACK in its own process.

All outer intervals have been seen in earlier research: results are exploratory.
Training never reads a foundation forecast. Selection only uses mature intervals.
"""
import argparse
import copy
import dataclasses
import gc
import time

import numpy as np
import torch
from torch.nn import functional as F

from common import ROOT, RUN, TRACK, Data, read, write, sha, evaluate, seasonal, compare
import pure_routes as pure
import scratch_core as core

OUT = RUN / 'generalization_20261101'
ORIGINS = [576, 720, 864, 1008, 1152, 1439]
STEPS = [100, 250, 500, 1000]
ARMS = ['control', 'regularized_ema', 'multiresolution', 'larger']


def config(arm, seed=42):
    source = 'refine_smooth_1.0' if TRACK == 'cell30' else 'sqrt_balanced'
    cfg = next(c for c in pure.configurations() if c.name == source)
    cfg = dataclasses.replace(cfg, name=arm, seed=seed)
    if arm == 'regularized_ema':
        cfg.dropout = .25
    elif arm == 'larger':
        cfg.width *= 2
    return cfg


def low_frequency_loss(out, batch):
    # Each non-overlapping 1h block contributes only when every label is visible.
    # No padded target or unknown post-cutoff value contributes, including h289.
    err = (out['point'] - batch['target']) / batch['sd'][None, :, None]
    err = err[:, :, :288].reshape(*err.shape[:2], 24, 12)
    mask = batch['mask'][:, :, :288].reshape(-1, 1, 24, 12).all(-1)
    mean = (err * batch['mask'][:, :, :288].reshape(-1, 1, 24, 12)).mean(-1)
    return (mean.square() * mask).sum() / (mask.sum() * err.shape[1]).clamp_min(1)


def objective(out, b, cfg, bank, arm):
    original = pure.objective(out, b, cfg, bank)
    return original + .25 * low_frequency_loss(out, b) if arm == 'multiresolution' else original


def register():
    obj = dict(track=TRACK, origins=ORIGINS, checkpoints=STEPS, arms=ARMS,
               initial_seeds=[42], repeated_seeds=[42, 1903, 2026],
               configs={a: dataclasses.asdict(config(a)) for a in ARMS},
               selection='Only origin s with s+289 <= outer origin; average five relative metrics vs control500. No outer-label selection.',
               blending='fixed weights 0, 0.1, 0.25; choose only on mature past windows; default weight0',
               exposed_history=True, blind_holdout=False,
               data=Data().fingerprint,
               sources={p.name: sha(p) for p in [ROOT / 'generalization_round.py', ROOT / 'pure_routes.py', ROOT / 'scratch_core.py', *sorted((ROOT/'pure_vendor').glob('*.py'))]})
    path = OUT / 'registration.json'
    if path.exists():
        assert read(path) == obj, 'Registration changed: use a separate study directory.'
    else:
        write(path, obj)
    return obj


def verify():
    core.runtime()
    d = Data()
    cfg = config('multiresolution')
    bank, model = pure.make(cfg, d, 720)
    other_data = Data()
    other_data.values[720:] = 1e9
    other, _ = pure.make(cfg, other_data, 720)
    np.testing.assert_array_equal(pure.prediction(model, bank, cfg), pure.prediction(model, other, cfg))
    b = bank.batch(torch.tensor([len(bank.origins)-2], device='cuda'))
    model.eval()
    original = objective(model(b), b, cfg, bank, 'multiresolution')
    changed = {k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()}
    for k in ['target', 'y']:
        changed[k].masked_fill_(~b['mask'].expand_as(changed[k]), 1e6)
    torch.testing.assert_close(original, objective(model(changed), changed, cfg, bank, 'multiresolution'), rtol=0, atol=0)
    # Test a complete one-hour block too, not just the all-masked case.
    b = bank.batch(torch.tensor([0], device='cuda'))
    initial = float(objective(model(b), b, cfg, bank, 'multiresolution').detach())
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    model.train()
    for _ in range(100):
        opt.zero_grad()
        loss = objective(model(b), b, cfg, bank, 'multiresolution')
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    model.eval()
    final = float(objective(model(b), b, cfg, bank, 'multiresolution').detach())
    assert final < initial * .95, (initial, final)
    np.testing.assert_array_equal(seasonal(d.values, 720)[0], seasonal(d.values, 720)[288])
    write(OUT/'checks.json', dict(prefix_invariant=True, masked_labels_invariant=True,
         single_batch_loss=[initial, final], lag289=True, torch=str(torch.__version__),
         cuda=torch.version.cuda, device=torch.cuda.get_device_name()))
    print('CHECKS_OK', TRACK, initial, final, flush=True)


def train(arm, origin, seed=42):
    registration = register()
    cfg = config(arm, seed)
    outdir = OUT / arm / f's{seed}' / str(origin)
    outdir.mkdir(parents=True, exist_ok=True)
    identity = dict(config=dataclasses.asdict(cfg), origin=origin, registration=sha(OUT/'registration.json'))
    if (outdir/'complete.json').exists():
        assert read(outdir/'complete.json')['identity'] == identity
        return
    core.runtime(seed)
    data = Data()
    bank, model = pure.make(cfg, data, origin)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=.05 if arm=='regularized_ema' else .01)
    average = None
    # Fixed diagnostic windows. Evaluation uses no RNG, preserving control RNG.
    diag_ids = torch.tensor(np.linspace(0, len(bank.origins)-2, min(8,len(bank.origins)-1)).astype(int), device='cuda')
    history = []
    tick = time.perf_counter()
    for step in range(1, max(STEPS)+1):
        model.train()
        b = bank.batch(torch.randint(len(bank.origins)-1, (cfg.windows,), device='cuda'))
        opt.zero_grad(set_to_none=True)
        loss = objective(model(b), b, cfg, bank, arm)
        assert torch.isfinite(loss)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if arm == 'regularized_ema' and step >= 50:
            if average is None:
                average = copy.deepcopy(model.state_dict())
            else:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        average[k].lerp_(v, .02)
        if step not in STEPS:
            continue
        raw_state = copy.deepcopy(model.state_dict()) if average is not None else None
        if average is not None:
            model.load_state_dict(average)
        p = pure.prediction(model, bank, cfg)
        np.save(outdir/f'prediction{step}.npy', p)
        torch.save(dict(state_dict=model.state_dict(), config=dataclasses.asdict(cfg), origin=origin, step=step), outdir/f'step{step}.pt')
        model.load_state_dict(torch.load(outdir/f'step{step}.pt', weights_only=True)['state_dict'])
        np.testing.assert_array_equal(p, pure.prediction(model, bank, cfg))
        with torch.no_grad():
            db = bank.batch(diag_ids)
            dv = model(db)
            train_obj = float(pure.objective(dv, db, cfg, bank))
            errors = (dv['point']-db['target'])/db['sd'][None,:,None]
            train_mse = float((errors.square()*db['weight']).sum()/(db['weight'].sum()*errors.shape[1]))
        row = dict(step=step, training_common_loss=train_obj, training_standardized_mse=train_mse,
                   batch_loss=float(loss.detach()), gradient_norm=float(gradient), seconds=time.perf_counter()-tick,
                   scores=evaluate(data,origin,p) if origin+289<=len(data.values) else None)
        history.append(row)
        write(outdir/'curve.json', history)
        print(TRACK, arm, seed, origin, step, 'train', round(train_obj,4), 'seconds', round(row['seconds'],1), flush=True)
        if raw_state is not None:
            model.load_state_dict(raw_state)
    write(outdir/'complete.json', dict(identity=identity, history=history, reload_exact=True,
          parameters=sum(x.numel() for x in model.parameters())))
    del bank, model, opt, average
    gc.collect()
    torch.cuda.empty_cache()


def analyze():
    data = Data()
    refs = {o: evaluate(data,o,np.load(OUT/'control'/'s42'/str(o)/'prediction500.npy')) for o in ORIGINS}
    rows = []
    for arm in ARMS:
        for step in STEPS:
            scores = [evaluate(data,o,np.load(OUT/arm/'s42'/str(o)/f'prediction{step}.npy')) for o in ORIGINS]
            rows.append(dict(arm=arm,step=step, exploratory=compare(scores,[refs[o] for o in ORIGINS])))
    sequential = []
    for outer in [1152,1439]:
        mature = [o for o in ORIGINS if o+289<=outer]
        ranking=[]
        for row in rows:
            arm,step=row['arm'],row['step']
            scores=[evaluate(data,o,np.load(OUT/arm/'s42'/str(o)/f'prediction{step}.npy')) for o in mature]
            result=compare(scores,[refs[o] for o in mature])
            if result['gain_percent']>0 and result['metric_wins']>=4 and result['fold_wins']>len(mature)/2 and result['worst_regression']<=2:
                ranking.append((result['gain_percent'],arm,step))
        _,arm,step=max(ranking) if ranking else (0.,'control',500)
        p=np.load(OUT/arm/'s42'/str(outer)/f'prediction{step}.npy')
        sequential.append(dict(outer=outer,selection_origins=mature,arm=arm,step=step,
                           result=compare([evaluate(data,outer,p)],[refs[outer]])))
    write(OUT/'diagnosis.json',dict(reference='same-seed control500; NOT latest fusion',
          exposed_history=True, curves=rows, chronological_selection=sequential))
    print('DIAGNOSIS',TRACK,sequential,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['verify','train','analyze'])
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    parser.add_argument('--origins',nargs='+',type=int,default=ORIGINS)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    # Advisory lock prevents simultaneous writers to this study on one server.
    import fcntl
    with (OUT/'worker.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        register()
        if args.mode=='verify':verify()
        elif args.mode=='analyze':analyze()
        else:
            assert (OUT/'checks.json').exists()
            for arm in args.arms:
                for seed in args.seeds:
                    for origin in args.origins:train(arm,origin,seed)
