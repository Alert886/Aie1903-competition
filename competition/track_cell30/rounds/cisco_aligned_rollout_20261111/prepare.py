"""Reuse identical visible prefixes and native forecast references."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parent/"cisco_forecast_residual_20261111"
OLD_CHILD=HERE.parent/"signed_cached_residual_20261111/diagnostic_cisco"


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding="utf-8"))
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def prepare(origin):
    assert origin in (861,1150,1439)
    if origin==1439:
        import study
        lock=read(HERE/"selection.json");assert lock["identity"]==study.identity()
        *_,fit_ok,control_ok=study.fit_reports(lock)
        assert fit_ok and control_ok,"Reject before anylate prefix/reference read"
    parent=OLD_CHILD if origin==1439 else NATIVE
    inp=parent/"inputs"/f"{origin}.npz";forecast=parent/"trained"/f"{origin}.npz"
    info=read(inp.with_suffix(".json"));meta=read(forecast.with_suffix(".json"))
    assert info["input_sha256"]==sha(inp) and meta["forecast_sha256"]==sha(forecast)
    assert meta["input_sha256"]==sha(inp) and meta["script_sha256"]==sha(NATIVE/"run_cisco.py")
    assert not info["sunday_used"] and not info["future_truth_present"] and info["max_label_weekday"]<origin-290
    destination=HERE/"inputs"/inp.name
    if destination.exists():raise FileExistsError(destination)
    destination.parent.mkdir(exist_ok=True);(HERE/"native_reference").mkdir(exist_ok=True)
    shutil.copy2(inp,destination);shutil.copy2(forecast,HERE/"native_reference"/forecast.name)
    write(destination.with_suffix(".json"),{"origin_original":origin,"max_label_weekday":info["max_label_weekday"],
        "sunday_used":False,"future_truth_present":False,"input_sha256":sha(destination),
        "source_sha256":sha(Path(__file__)),"plan_sha256":sha(HERE/"PLAN.json"),
        "native_reference_sha256":sha(forecast),"parent_input_metadata_sha256":sha(inp.with_suffix(".json"))})
    if origin==1439:
        meta=read(destination.with_suffix(".json"));meta["selection_sha256"]=sha(HERE/"selection.json")
        write(destination.with_suffix(".json"),meta)
    print(origin,"COPIED_IDENTICAL_CONTEXT_AND_NATIVE_REFERENCE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins",nargs="+",type=int,default=[861,1150])
    for origin in parser.parse_args().origins:prepare(origin)
