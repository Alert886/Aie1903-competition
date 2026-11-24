"""Isolated late replay; qualification and identity checks precede late inputs."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import study

HERE=Path(__file__).resolve().parent
DIAG=HERE/"diagnostic"
CROSS=DIAG/"crossseries"
ALIGNED=DIAG/"aligned"
R=HERE.parent
P15=R/"crossseries_forecast_risk_20261111"
P16=R/"cisco_aligned_rollout_20261111"
P14=R/"signed_cached_residual_20261111/diagnostic_cisco"
joint=study.operational.parent.parent.combo
foundation=joint.aligned.foundation
peer=study.operational.parent.peer
core=study.core


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def guard():
    phase=read(HERE/"POSTFREEZE_PLAN.json")
    assert phase["postfreeze_source_sha256"]==sha(Path(__file__))
    assert phase["selection_sha256"]==sha(HERE/"selection.json")
    assert phase["study_sha256"]==sha(HERE/"study.py")
    lock=read(HERE/"selection.json")
    assert lock["identity"]==study.identity()
    *_,fit_ok,comparison_ok=study.fit_reports(lock)
    assert fit_ok and comparison_ok,"Refuse before any late context or teacher read"
    return lock


def copy(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():raise FileExistsError(destination)
    shutil.copy2(source,destination)


GATEWAY='''"""Child recipe activation belongs to frozen Trial23, not failed Trial15."""
from pathlib import Path
import importlib.util,sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
spec=importlib.util.spec_from_file_location("child_activation23",root/"study.py")
active=importlib.util.module_from_spec(spec);spec.loader.exec_module(active)
def identity():return active.identity()
def fit_reports(lock):return active.fit_reports(lock)
'''


RUNNER='''"""Run fixed recipe banks after checking the prepared activation assets."""
from pathlib import Path
import hashlib,json,subprocess
root=Path(__file__).resolve().parent
record=json.loads((root/"server_activation.json").read_text())
for name,expected in record["files"].items():
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
cross=root/"crossseries";aligned=root/"aligned"
recipes=[("chronos","/root/aie1903/aggregate_gls_20261111/env/bin/python","/root/aie1903/aggregate_gls_20261111/weights"),
 ("cisco","/root/aie1903/cisco_forecast_20261111/env311/bin/python","/root/aie1903/cisco_forecast_20261111/weights")]
for family,python,weights in recipes:
 subprocess.run([python,"-u",str(cross/"run_bank.py"),family,"--weights",weights,"--origins","864","1149"],check=True)
link=aligned/"weights";target=Path(recipes[1][2])
if not link.exists():link.symlink_to(target,target_is_directory=True)
assert link.resolve()==target.resolve()
subprocess.run([recipes[1][1],"-u",str(aligned/"run_cisco.py"),"--origins","1439"],check=True)
print("POSTFREEZE_NATIVE_BANKS_COMPLETE",flush=True)
'''


def prepare():
    guard()
    if DIAG.exists():raise FileExistsError(DIAG)
    CROSS.mkdir(parents=True);ALIGNED.mkdir()
    for name in ("PLAN.json","common.py","prepare.py","preflight.py","run_bank.py","train_teachers.py","source_preflight.json"):
        copy(P15/name,CROSS/name)
    for family in ("chronos","cisco"):copy(P15/"checkpoints"/f"{family}.json",CROSS/"checkpoints"/f"{family}.json")
    for n in (288,576):
        for suffix in ("npz","json"):
            copy(P15/"inputs"/f"{n}.{suffix}",CROSS/"inputs"/f"{n}.{suffix}")
            for family in ("chronos","cisco"):copy(P15/f"bank_{family}"/f"{n}.{suffix}",CROSS/f"bank_{family}"/f"{n}.{suffix}")
    (CROSS/"study.py").write_text(GATEWAY,encoding="utf-8",newline="\n")
    copy(HERE/"selection.json",CROSS/"selection.json")
    spec=importlib.util.spec_from_file_location("late_prefix_recipe",P15/"prepare.py")
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    for n in (864,1149):
        # This exact frozen reader skips original rows0..289 before parsing.
        raw,dates,names,difference=reader.load_prefix(n)
        future=pd.date_range(dates[-1]+pd.Timedelta(minutes=5),periods=289,freq="5min")
        path=CROSS/"inputs"/f"{n}.npz"
        np.savez_compressed(path,history=raw,timestamps=dates.asi8,future_timestamps=future.asi8,columns=np.array(names))
        write(path.with_suffix(".json"),{"origin_weekday":n,"max_label_weekday":n-1,"shape":list(raw.shape),
            "sunday_observations_parsed":0,"future_truth_present":False,"input_sha256":sha(path),
            "preflight_sha256":sha(CROSS/"source_preflight.json"),"preparer_sha256":sha(P15/"prepare.py"),
            "helper_sha256":sha(CROSS/"common.py"),"plan_sha256":sha(CROSS/"PLAN.json"),
            "mapping_max_difference_on_visible_prefix":difference,"activation_selection_sha256":sha(HERE/"selection.json"),
            "activation_plan_sha256":sha(HERE/"POSTFREEZE_PLAN.json"),"orchestrator_sha256":sha(Path(__file__)),
            "provenance":"Frozen15 load_prefix reader plus Trial23 serializer/activation; child PLAN is immutable recipe15, not its failed selection."})
    for name in ("PLAN.json","run_cisco.py","rollout.py","checkpoint.json"):copy(P16/name,ALIGNED/name)
    copy(Path(__file__),ALIGNED/"prepare.py")
    copy(HERE/"selection.json",ALIGNED/"selection.json")
    native=P14/"inputs/1439.npz";reference=P14/"trained/1439.npz"
    info=read(native.with_suffix(".json"));refinfo=read(reference.with_suffix(".json"))
    assert info["input_sha256"]==sha(native) and not info["sunday_used"] and not info["future_truth_present"]
    assert info["max_label_weekday"]==1148 and refinfo["forecast_sha256"]==sha(reference)
    assert refinfo["input_sha256"]==sha(native)
    assert refinfo["script_sha256"]==sha(R/"cisco_forecast_residual_20261111/run_cisco.py")
    assert refinfo["checkpoint_sha256"]==sha(P16/"checkpoint.json")
    assert refinfo["plan_sha256"]==sha(R/"signed_cached_residual_20261111/PLAN.json")
    with np.load(native,allow_pickle=False) as a,np.load(CROSS/"inputs/1149.npz",allow_pickle=False) as b:
        np.testing.assert_array_equal(a["history"],b["history"][:,:30])
        np.testing.assert_array_equal(a["timestamps"],b["timestamps"])
        np.testing.assert_array_equal(a["future_timestamps"],b["future_timestamps"])
    copy(native,ALIGNED/"inputs/1439.npz");copy(reference,ALIGNED/"native_reference/1439.npz")
    write(ALIGNED/"inputs/1439.json",{"origin_original":1439,"input_sha256":sha(native),"max_label_weekday":1148,
        "sunday_used":False,"future_truth_present":False,"source_sha256":sha(Path(__file__)),
        "plan_sha256":sha(ALIGNED/"PLAN.json"),"selection_sha256":sha(HERE/"selection.json"),
        "native_reference_sha256":sha(reference),"activation_plan_sha256":sha(HERE/"POSTFREEZE_PLAN.json"),
        "parent_input_metadata_sha256":sha(native.with_suffix(".json")),"provenance":"Recipe16, independently qualified Trial23 activation."})
    (DIAG/"run_late_banks.py").write_text(RUNNER,encoding="utf-8",newline="\n")
    server=[]
    for directory in (CROSS,ALIGNED):
        for f in directory.rglob("*"):
            if f.is_file() and not any(part.startswith("bank_") for part in f.relative_to(directory).parts):server.append(f)
    server.append(DIAG/"run_late_banks.py")
    record={"selection_sha256":sha(HERE/"selection.json"),"postfreeze_plan_sha256":sha(HERE/"POSTFREEZE_PLAN.json"),
        "files":{f.relative_to(DIAG).as_posix():sha(f) for f in server}}
    write(DIAG/"server_activation.json",record)
    write(HERE/"prepared_assets.json",{"selection_sha256":sha(HERE/"selection.json"),
        "files":{f.relative_to(HERE).as_posix():sha(f) for f in DIAG.rglob("*") if f.is_file()}})
    print("LATE_CONTEXTS_PREPARED_UNDER_TRIAL23",flush=True)


def verify_assets():
    guard()
    assets=read(HERE/"prepared_assets.json")
    assert assets["selection_sha256"]==sha(HERE/"selection.json")
    for name,expected in assets["files"].items():assert sha(HERE/name)==expected,name


def verify_banks():
    verify_assets()
    for family in ("chronos","cisco"):
        assert sha(CROSS/"run_bank.py")==sha(P15/"run_bank.py")
        for n in (864,1149):
            path=CROSS/f"bank_{family}"/f"{n}.npz";meta=read(path.with_suffix(".json"))
            for key,source in {"forecast_sha256":path,"input_sha256":CROSS/"inputs"/f"{n}.npz",
                "worker_sha256":CROSS/"run_bank.py","helper_sha256":CROSS/"common.py",
                "plan_sha256":CROSS/"PLAN.json","checkpoint_sha256":CROSS/"checkpoints"/f"{family}.json"}.items():
                assert meta[key]==sha(source)
            assert meta["max_label_weekday"]==n-1
            with np.load(path,allow_pickle=False) as data,np.load(CROSS/"inputs"/f"{n}.npz",allow_pickle=False) as inp:
                assert data["support"].shape==(21 if family=="chronos" else 15,289,217)
                assert np.isfinite(data["support"]).all() and np.isfinite(data["native_point"]).all()
                np.testing.assert_array_equal(data["future_timestamps"],inp["future_timestamps"])
    path=ALIGNED/"trained/1439.npz";meta=read(path.with_suffix(".json"))
    for key,source in {"forecast_sha256":path,"input_sha256":ALIGNED/"inputs/1439.npz",
        "script_sha256":ALIGNED/"run_cisco.py","rollout_sha256":ALIGNED/"rollout.py",
        "checkpoint_sha256":ALIGNED/"checkpoint.json","plan_sha256":ALIGNED/"PLAN.json"}.items():assert meta[key]==sha(source)
    assert meta["first128_exactly_equal_native"] and meta["max_label_weekday"]==1148
    with np.load(path,allow_pickle=False) as actual,np.load(ALIGNED/"native_reference/1439.npz",allow_pickle=False) as reference:
        np.testing.assert_array_equal(actual["raw_quantiles"][:,:128],reference["raw_quantiles"][:,:128])
        np.testing.assert_array_equal(actual["native_mean"][:128],reference["native_mean"][:128])
        np.testing.assert_array_equal(actual["cell30"],peer.risk_heads(actual["support"],actual["native_mean"],actual["levels"]))


def train():
    verify_banks()
    assert sha(CROSS/"train_teachers.py")==sha(P15/"train_teachers.py")
    subprocess.run([sys.executable,"-X","utf8",str(CROSS/"train_teachers.py"),"--origins","1149","--arms","pooled217"],check=True)


def assemble():
    verify_banks()
    if (HERE/"late_pack.npz").exists():raise FileExistsError("late_pack.npz")
    seeds=[]
    for seed in (1903,42):
        path=CROSS/"trained"/f"1149_pooled217_s{seed}.npz";meta=read(path.with_suffix(".json"))
        for key,source in {"forecast_sha256":path,"input_sha256":CROSS/"inputs/1149.npz",
            "trainer_sha256":CROSS/"train_teachers.py","helper_sha256":CROSS/"common.py",
            "plan_sha256":CROSS/"PLAN.json"}.items():assert meta[key]==sha(source)
        assert meta["max_training_label_weekday"]==1148 and not meta["sunday_used"] and meta["train_rows"]==861*217
        for key,expected in meta["bank_sources"].items():
            n,family=key.split("_");assert sha(CROSS/f"bank_{family}"/f"{n}.npz")==expected
        for model in meta["models"]:assert sha(CROSS/"trained/models"/model["model_file"])==model["model_sha256"]
        with np.load(path,allow_pickle=False) as data:seeds.append(data["cell30"].copy())
    with np.load(CROSS/"inputs/1149.npz",allow_pickle=False) as data:
        history=data["history"].copy();future=data["future_timestamps"].copy()
    indices,weights,mu,records=peer.fit_graph(history,"target29")
    folder=DIAG/"peers";folder.mkdir()
    np.savez_compressed(folder/"1149_graph.npz",indices=indices,weights=weights,mu=mu)
    write(folder/"1149_graph.json",{"kernel_sha256":sha(peer.HERE/"build_peers.py"),"records":records,
        "selection_sha256":sha(HERE/"selection.json"),"input_sha256":sha(CROSS/"inputs/1149.npz"),"max_observation_weekday":1148})
    forecasts={}
    for family in ("chronos","cisco"):
        with np.load(CROSS/f"bank_{family}/1149.npz",allow_pickle=False) as data:
            support,point=peer.transfer(data["support"],data["native_point"],indices,weights,mu)
            levels=data["levels"].copy()
        forecasts[family]=peer.risk_heads(support,point,levels)
        np.savez_compressed(folder/f"1149_{family}.npz",cell30=forecasts[family],support=support,native_point=point,levels=levels,future_timestamps=future)
    with np.load(ALIGNED/"trained/1439.npz",allow_pickle=False) as data:aligned=data["cell30"].copy()
    f=foundation.teacher(1439)
    output=HERE/"late_pack.npz"
    np.savez_compressed(output,foundation=f,aligned_cisco=aligned,crossseries=np.stack(seeds),
        peer_chronos=forecasts["chronos"],peer_cisco=forecasts["cisco"],future_timestamps=future)
    sources={path.relative_to(HERE).as_posix():sha(path) for path in DIAG.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".npz",".json",".py",".txt")}
    write(output.with_suffix(".json"),{"forecast_sha256":sha(output),"selection_sha256":sha(HERE/"selection.json"),
        "postfreeze_source_sha256":sha(Path(__file__)),"postfreeze_plan_sha256":sha(HERE/"POSTFREEZE_PLAN.json"),
        "max_label_weekday":1148,"sunday_used":False,"future_truth_present":False,"files":sources,
        "foundation_sources":{str(seed):sha(foundation.HERE/"trained"/f"1439_s{seed}.npz") for seed in (1903,42)}})
    print("LATE_PACK_FROZEN_BEFORE_TRUTH",flush=True)


def formula(p,teachers):
    a,b,c,d,e=teachers
    single=joint.aligned.cisco.columns
    return np.concatenate([study.previous.columns(p,a),single(p,b),study.previous.columns(p,c),single(p,d),single(p,e)],axis=1)


def evaluate():
    lock=guard();verify_banks()
    path=HERE/"late_pack.npz";meta=read(path.with_suffix(".json"))
    assert meta["forecast_sha256"]==sha(path) and meta["selection_sha256"]==sha(HERE/"selection.json")
    assert meta["postfreeze_source_sha256"]==sha(Path(__file__)) and meta["postfreeze_plan_sha256"]==sha(HERE/"POSTFREEZE_PLAN.json")
    assert meta["max_label_weekday"]==1148 and not meta["sunday_used"] and not meta["future_truth_present"]
    for name,expected in meta["files"].items():assert sha(HERE/name)==expected,name
    for seed,expected in meta["foundation_sources"].items():assert sha(foundation.HERE/"trained"/f"1439_s{seed}.npz")==expected
    fits=study.previous.load_cases(core.FIT)
    for origin,c in fits.items():
        _,b=joint.aligned.raw_teachers(origin)
        d,e=peer.teacher(origin,"target29")
        teachers=(foundation.teacher(origin),b,joint.cross.new_teacher(origin,"pooled217"),d,e)
        np.testing.assert_array_equal(formula(c["p"],teachers),study.operational.columns(c["p"],origin))
    with np.load(path,allow_pickle=False) as data:
        teachers=tuple(data[k].copy() for k in ("foundation","aligned_cisco","crossseries","peer_chronos","peer_cisco"))
        future=data["future_timestamps"].copy()
    for a,shape in zip(teachers,((2,5,289,30),(5,289,30),(2,5,289,30),(5,289,30),(5,289,30))):
        assert a.shape==shape and np.isfinite(a).all() and (a>=0).all()
    # First target-window truth access is after all qualification/source/column checks.
    cases=study.previous.load_cases(core.ORIGINS)
    np.testing.assert_array_equal((future//(60*10**9))%1440,cases[1439]["minutes"])
    predictions={};clipping={}
    def predict(frames,name):
        rows={};qs=[]
        for origin,c in frames.items():
            p=c["p"];d=study.operational.columns(p,origin) if origin in core.FIT else formula(p,teachers)
            raw=(d@np.array(lock["weights"])).reshape(p.shape);delta=np.clip(raw,-.09*p,.09*p);q=p+delta
            assert np.isfinite(q).all() and np.max(np.abs(q/p-1))<=.09+1e-10
            predictions[f"{name}_{origin}"]=q;qs.append(q);rows[str(origin)]=core.compare(c["y"],p,q)
            clipping[f"{name}_{origin}"]={"count":int(np.count_nonzero(raw!=delta)),"max_raw_excess_fraction":float(max(np.max(np.abs(raw/p))-.09,0.))}
        return {"windows":rows,"pooled":core.compare(np.concatenate([c["y"] for c in frames.values()]),
            np.concatenate([c["p"] for c in frames.values()]),np.concatenate(qs))}
    main=predict(cases,"weekday_probability");legacy={}
    for name,frames in study.previous.fixed_legacy.load(core.ORIGINS).items():
        legacy[name]=predict({o:dict(cases[o],p=p) for o,p in frames.items()},name)
    gates={"1439":bool(min(main["windows"]["1439"]["gain_pct"])>=.05),
        "pooled":bool(min(main["pooled"]["gain_pct"])>=.05),
        "legacy":bool(all(min(v["pooled"]["gain_pct"])>=-1e-8 and
            all(min(w["gain_pct"])>=-1.-1e-8 for w in v["windows"].values()) for v in legacy.values()))}
    np.savez_compressed(HERE/"post_predictions.npz",**predictions)
    report={"selection_sha256":sha(HERE/"selection.json"),"late_pack_sha256":sha(path),
        "weekday_proxy":main,"legacy_stress_not_sealed_sunday":legacy,"prediction_clipping":clipping,
        "gates":gates,"offline_gate_passed":all(gates.values()),"1439_scored":True,"legacy_scored":True,
        "sunday_development_or_reserve_scored":False,"pending_three_reviews":True,"accepted_improvement_count":0,
        "formal_csv":None,"official_submission":False,"official_target_each_gain_pct":1,
        "prediction_sha256":sha(HERE/"post_predictions.npz")}
    write(HERE/"post_evaluation.json",report)
    print(json.dumps({"gates":gates,"1439_gain_pct":main["windows"]["1439"]["gain_pct"],"pooled_gain_pct":main["pooled"]["gain_pct"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("prepare","train","assemble","evaluate"))
    {"prepare":prepare,"train":train,"assemble":assemble,"evaluate":evaluate}[parser.parse_args().stage]()
