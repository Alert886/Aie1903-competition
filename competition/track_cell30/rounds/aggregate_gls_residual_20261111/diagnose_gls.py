"""Complete the promised unclipped GLS records after freeze; never select on them."""

import numpy as np
import study

HERE,core=study.HERE,study.core


def main():
    path=HERE/"gls_unclipped.npz"
    if path.exists():raise FileExistsError(path)
    lock=core.read(HERE/"selection.json")
    assert lock["identity"]==study.identity()
    cases=study.previous.load_cases(core.FIT)
    constraint=np.r_[1.,-np.ones(30)]
    saved,rows={},{}
    for origin in core.FIT:
        p=cases[origin]["p"]
        with np.load(HERE/"inputs"/f"{origin}.npz",allow_pickle=False) as file:
            raw=file["history"].copy()
        truth=np.c_[raw[-289:].sum(axis=1),raw[-289:]]
        with np.load(HERE/"trained"/f"{origin}.npz",allow_pickle=False) as file:
            for kind,index in (("median",0),("mean",1)):
                error=file["hindcast_"+kind]-truth
                covariance=np.cov(error,rowvar=False,ddof=1)
                diagonal=np.diag(np.diag(covariance))
                nodes=np.c_[file["future_"+kind][:,0],p]
                for control in (False,True):
                    name=f"{origin}_{kind}_{'diagonal' if control else 'main'}"
                    matrix=diagonal.copy() if control else .5*covariance+.5*diagonal
                    matrix+=np.eye(31)*(1e-8*np.trace(covariance)/31)
                    vector=matrix@constraint/(constraint@matrix@constraint)
                    coherent=nodes-(nodes@constraint)[:,None]*vector[None]
                    fields=study.teacher(origin,control)
                    delta=fields[index]*(fields[index+2]-p.sum(axis=1)[:,None])
                    np.testing.assert_allclose(coherent[:,1:]-p,delta,rtol=1e-11,atol=1e-7)
                    coherence=np.max(abs(coherent@constraint))
                    assert coherence/np.max(abs(coherent))<1e-12
                    saved[name+"_nodes_before"]=nodes
                    saved[name+"_nodes_after"]=coherent
                    saved[name+"_W"]=matrix
                    rows[name]={"max_absolute_coherence_residual":float(coherence),
                        "negative_unclipped_bottom_points":int((coherent[:,1:]<0).sum())}
    np.savez_compressed(path,**saved)
    core.write(HERE/"gls_diagnostic.json",{"purpose":"Postfreeze storage completion only; not used in fitting or selection",
        "storage_gap":"PLAN promised unclipped node vectors; initial trained output stored only model forecasts. This diagnostic completes that artifact without changing frozen model or fit.",
        "selection_sha256":core.sha(HERE/"selection.json"),"script_sha256":core.sha(__import__('pathlib').Path(__file__)),
        "artifact_sha256":core.sha(path),"origins":list(core.FIT),"1439_scored":False,"rows":rows})
    print(rows)


if __name__=="__main__":main()
