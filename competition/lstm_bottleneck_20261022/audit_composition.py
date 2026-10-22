"""Post-freeze composition diagnostics, CPU only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sync_bundle import sha

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent


def gate(values,o,p):
    index=np.arange(o-288,o)
    # Keep the registered arithmetic order (not log(a/b)) for tight reproduction.
    dz=np.clip(np.log(values[index])-np.log(values[index-288]),-np.log(3),np.log(3))
    blocks=((index%288)*6)//288
    variance=np.stack([np.minimum(.5*np.var(dz[blocks==i],axis=0),1.) for i in range(6)])
    future=(((o+np.arange(289))%288)*6)//288
    return p*(np.exp(np.clip(-.1*variance[future]*300000/(p+300000),-np.log(1.5),0))*1.0045)


def main():
    rows=json.loads((ROOT/"runs/all_dev_results.json").read_text(encoding="utf-8"))
    frozen=json.loads((ROOT/"runs/frozen.json").read_text(encoding="utf-8"))
    assert "candidates" in frozen
    values=pd.read_csv(PROJECT/"lstm_scratch/data/cell_217_train.csv",nrows=1008).iloc[:,1:].to_numpy(np.float64)
    means=0
    formulas=0
    maximum=0.
    historical=[]
    for row in rows:
        for o in [720,864,1008]:
            normals=[np.load(ROOT/f"runs/models/{row['recipe']}/{seed}/{o}/step{row['step']:04}.npy",allow_pickle=False) for seed in [42,1903,2026]]
            normal=np.mean(normals,axis=0)
            np.testing.assert_array_equal(normal,np.load(ROOT/f"runs/final/{row['id']}/normal/equal_average/{o}.npy",allow_pickle=False))
            means+=1
            base=np.load(PROJECT/f"lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy",allow_pickle=False)
            old=np.load(PROJECT/f"lstm_accuracy_next/runs/final/member2/equal_average/{o}.npy",allow_pickle=False)
            for seed,norm in [("equal_average",normal),*zip([42,1903,2026],normals)]:
                computed=gate(values[:o],o,base+.525*(norm-old))
                saved=np.load(ROOT/f"runs/final/{row['id']}/{seed}/{o}.npy",allow_pickle=False)
                relative=float(np.max(np.abs(computed-saved)/np.maximum(1,np.abs(saved))))
                maximum=max(maximum,relative)
                np.testing.assert_allclose(computed,saved,rtol=1e-14,atol=1e-8)
                formulas+=1
    report=dict(passed=True,normal_seed_means=means,gate_formulas=formulas,max_formula_relative=maximum,
        historical_control_retraining_comparison=False,
        note="The new zero-KL control has a different architecture from the prior champion; it is not expected to replay the old IID network. Cross-OS exp tolerance is separate from exact fixed-weight CUDA reload.")
    (ROOT/"runs/composition_audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
