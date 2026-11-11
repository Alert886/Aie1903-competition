"""Reuse the exact fixed batch08 solver with only this trial's prepared inputs."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch08'))
import solve
solve.HERE=HERE
def main():
    solve.main()
    path=HERE/'selection.json'
    result=json.loads(path.read_text(encoding='utf-8'))
    control=json.loads((HERE.parent/'batch08/selection.json').read_text(encoding='utf-8'))
    increment=result['minimum_fit_gain_pct']-control['minimum_fit_gain_pct']
    result['increment_pp_vs_batch08']=increment
    result['increment_gate_pass']=bool(increment>=.01)
    result['eligible_before1439']=bool(result['eligible_before1439'] and result['increment_gate_pass'])
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
