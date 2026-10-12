"""Development-only loss/LR refinement, registered after structural screening and before final audit."""
from pathlib import Path
from dataclasses import replace
import os
import signal
import time
from research.common import ROOT,Data,BUDGET,Budget,read_json,write_json,sha
from research.model import Config
from research.experiment import folds

def main():
    out=ROOT/'runs/main'
    while not (out/'extended.json').exists():
        status=Path('/proc/6198/stat')
        if not status.exists() or status.read_text().split()[2]=='Z':
            raise RuntimeError('Structure search stopped without completing extended.json')
        time.sleep(10)
    while BUDGET.with_suffix('.lock').exists(): time.sleep(1)
    if (out/'frozen.json').exists() or (out/'audit.json').exists(): raise RuntimeError('Too late to refine after freeze')
    original=out/'structural_extended.json'
    if not original.exists(): write_json(original,read_json(out/'extended.json'))
    rows=read_json(original); baseline=Config(**rows[0]['config'])
    cases=[replace(baseline,name='refine_loss_'+loss,loss=loss)
           for loss in ['log_mse','balanced','huber','frequency','pinball'] if loss!=baseline.loss]
    cases += [replace(baseline,name='refine_lr_'+str(lr),lr=lr) for lr in [1e-4,1e-3] if lr!=baseline.lr]
    plan={'stage':'Adaptive development-only refinement of the winning structure',
          'selection_source_sha256':sha(original),'script_sha256':sha(__file__),
          'max_epochs':100,'patience':12,'configs':[cfg.to_dict() for cfg in cases],
          'reason':'Apply loss comparison to the winning structure itself, and test learning rates at its capacity.',
          'final_labels_read':False,'global_budget_unchanged':True}
    path=out/'refinement_plan.json'
    if path.exists() and read_json(path)!=plan: raise ValueError('Refinement registration changed')
    write_json(path,plan)
    data=Data(); refinements=[]
    with Budget(BUDGET,'search') as budget:
        for cfg in cases:
            # Keep seed-42 checkpoints in the usual search cache so stability reuses them.
            row=folds(data,cfg,out/'search','cuda',100,budget); row['stage']='winner_refinement'
            refinements.append(row)
            write_json(out/'refinements.json',sorted(refinements,key=lambda r:r['rank_key']))
    write_json(out/'extended.json',sorted(rows+refinements,key=lambda r:r['rank_key']))
    screening=out/'structural_screening.json'
    if not screening.exists(): write_json(screening,read_json(out/'screening.json'))
    write_json(out/'screening.json',sorted(read_json(screening)+refinements,key=lambda r:r['rank_key']))
    command=Path('/proc/6095/cmdline').read_bytes()
    if b'run_research.sh' not in command: raise RuntimeError('Original orchestrator identity changed')
    os.kill(6095,signal.SIGCONT)
    print('REFINEMENT_COMPLETE; original orchestrator resumed for seeds, freeze, and final evaluation.',flush=True)

if __name__=='__main__': main()
