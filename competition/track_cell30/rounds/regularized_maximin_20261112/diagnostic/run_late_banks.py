"""Run fixed recipe banks after checking the prepared activation assets."""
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
