"""NumPy-only replay of registered DEV research outputs; no forecast fitting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--candidate",required=True)
    parser.add_argument("--origin",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    results=json.loads((ROOT/"runs/all_dev_results.json").read_text(encoding="utf-8"))
    row=next(x for x in results if x["id"]==args.candidate)
    reg=json.loads((ROOT/"runs/registration.json").read_text(encoding="utf-8"))
    if args.origin not in [720,864,1008]:
        raise ValueError("This replay entry is DEV research only; no unconfirmed official candidate")
    o=args.origin
    raw=PROJECT/"lstm_scratch/data/cell_217_train.csv"
    assert sha(raw)==reg["data"]["train_sha256"]
    with raw.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.reader(f)
        next(reader)
        # Prefix-only values for the existing fixed gate, no scoring labels.
        values=np.array([[float(v) for v in next(reader)[1:]] for _ in range(o)])
    paths=[ROOT/f"runs/models/{row['recipe']}/{seed}/{o}/step{row['step']:04}.npy" for seed in [42,1903,2026]]
    audit=json.loads((ROOT/"runs/audit_cuda.json").read_text(encoding="utf-8"))
    for seed,path in zip([42,1903,2026],paths):
        expected=next(x for x in audit["rows"] if x["recipe"]==row["recipe"] and x["step"]==row["step"] and x["origin"]==o and x["seed"]==seed)
        assert sha(path)==expected["prediction_sha256"]
    normal=np.mean([np.load(p,allow_pickle=False) for p in paths],axis=0)
    base=PROJECT/f"lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy"
    old=PROJECT/f"lstm_accuracy_next/runs/final/member2/equal_average/{o}.npy"
    for path in [base,old]:
        assert sha(path)==reg["reference_DEV_hashes"][path.relative_to(PROJECT).as_posix()]
    pred=np.load(base,allow_pickle=False)+.525*(normal-np.load(old,allow_pickle=False))
    history=np.arange(o-288,o)
    dz=np.clip(np.log(values[history])-np.log(values[history-288]),-np.log(3),np.log(3))
    block=((history%288)*6)//288
    var=np.stack([np.minimum(.5*dz[block==b].var(0),1.) for b in range(6)])
    future=(((o+np.arange(289))%288)*6)//288
    pred=pred*(np.exp(np.clip(-.1*var[future]*300000/(pred+300000),-np.log(1.5),0))*1.0045)
    canonical=ROOT/f"runs/final/{row['id']}/equal_average/{o}.npy"
    np.testing.assert_allclose(pred,np.load(canonical,allow_pickle=False),rtol=1e-14,atol=1e-8)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    # Preserve canonical bytes after verifying computation. NumPy exp may differ
    # by <1e-14 relative error between Windows/Linux math libraries.
    args.out.write_bytes(canonical.read_bytes())
    print(json.dumps(dict(candidate=row["id"],origin=o,sha256=sha(args.out),
        computation_checked=True,canonical_bytes_preserved=True,
        status="research_DEV_only",qualified_for_confirmation=row["qualifies"])))


if __name__=="__main__":
    main()
