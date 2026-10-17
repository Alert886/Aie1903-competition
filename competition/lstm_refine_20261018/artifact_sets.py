"""Describe compact NumPy replay versus full research history for publication."""
import json
from pathlib import Path
from bundle import ALLOWED
ROOT=Path(__file__).resolve().parent

def main():
    allfiles={p.relative_to(ROOT).as_posix():p.stat().st_size for p in ROOT.rglob('*') if p.is_file()
        and p.suffix in ALLOWED and p.name not in ['delivery_manifest.json','artifact_sets.json']
        and not any(q.startswith('.!!!') or q=='__pycache__' for q in p.relative_to(ROOT).parts)}
    latest={'predict_frozen.py','README.md','cache_protocol.json','runs/cache_frozen.json','runs/cache_confirmation.json',
        'runs/cache_registration.json','runs/cache_numpy_replay_audit.json','runs/cache_csv_byte_replay.json',
        'runs/frozen_predict_catalog.json','runs/csv_validation.json'}
    latest.update(p for p in allfiles if p.startswith('runs/cache_replay_inputs/') and p.endswith('.npy'))
    latest.update(p for p in allfiles if p.startswith('runs/cache_final/') and (p.endswith('.npy') or p.endswith('/candidate_official.csv')))
    assert latest<=allfiles.keys()
    out={'paths_relative_to':'lstm_refine_20261018','latest_numpy_replay':{'files':sorted(latest),'bytes':sum(allfiles[p] for p in latest),
        'requires':'Python standard library and NumPy only; no Torch, pandas, old weights or raw data needed for cache mode'},
      'additional_full_history':{'files':sorted(allfiles.keys()-latest),'bytes':sum(v for k,v in allfiles.items() if k not in latest)},
      'metadata_always_include':['artifact_sets.json','delivery_manifest.json'],
      'ssl_weight_replay_external_dependencies':['../lstm_accuracy_next/accuracy.py','../lstm_pure_next/pure_lstm.py',
        '../lstm_scratch/lstm_lab/core.py','../lstm_scratch/data/cell_217_train.csv','../lstm_scratch/data/cell_217_test.csv'],
      'default_note':'Pure cached combinations are additional retained candidates; existing pure default and mixed-model default are unchanged.'}
    (ROOT/'artifact_sets.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    print({k:{'files':len(v['files']),'bytes':v['bytes']} for k,v in out.items() if isinstance(v,dict)})

if __name__=='__main__':main()
