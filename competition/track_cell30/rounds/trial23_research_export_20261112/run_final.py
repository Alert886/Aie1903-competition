from pathlib import Path
import hashlib,json,subprocess
r=Path(__file__).resolve().parent
for name,expected in json.loads((r/"server_assets.json").read_text()).items():
 assert hashlib.sha256((r/name).read_bytes()).hexdigest()==expected,name

for cmd in [['/root/aie1903/aggregate_gls_20261111/env/bin/python', '-u', '/root/aie1903/trial23_research_export_20261112/crossseries/run_bank.py', 'chronos', '--weights', '/root/aie1903/aggregate_gls_20261111/weights', '--origins', '1152', '1438'], ['/root/aie1903/cisco_forecast_20261111/env311/bin/python', '-u', '/root/aie1903/trial23_research_export_20261112/crossseries/run_bank.py', 'cisco', '--weights', '/root/aie1903/cisco_forecast_20261111/weights', '--origins', '1152', '1438'], ['/root/aie1903/cisco_forecast_20261111/env311/bin/python', '-u', '/root/aie1903/trial23_research_export_20261112/aligned_final.py']]:
 subprocess.run(cmd,check=True)
print("RESEARCH_FINAL_BANKS_COMPLETE",flush=True)
