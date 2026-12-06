"""Contract and risk checks without importing legacy training entry points."""
import ast
import copy
import numpy as np
import pandas as pd
from common import *

def functions(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    nodes = [copy.deepcopy(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace

def contracts(file, call_name, function_name):
    tree = ast.parse(file.read_text(encoding='utf-8'))
    definition = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function_name)
    names = [n.arg for n in definition.args.args]
    result=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id==call_name:
            result.append({'line':node.lineno, 'arguments':dict(zip(names,map(ast.unparse,node.args)))})
    return result

def main():
    out = HERE/'preflight_results.json'
    if out.exists(): raise FileExistsError(out)
    scripts=ROOT/'track_cell30/scripts'
    c=contracts(scripts/'round81_cell30_eight_phase.py','build_r81_for_origin','build_r81_for_origin')
    assert any(x['arguments']['r60']=='r60_o' for x in c)
    assert any(x['arguments']['r60']=="up1728['r65_br']" for x in c)
    ns={'np':np,'pd':pd}
    functions(scripts/'round81_cell30_eight_phase.py',['eight_phase_weights'],ns)
    w=ns['eight_phase_weights'](pd.to_datetime(['2024-12-05 23:55','2024-12-06 00:00']))
    assert w[7][0,0]==1 and w[0][1,0]==1
    y=np.array([[1.,299999.,300000.,999999.,1e6]])
    p=y*np.array([[2.,1.,1.5,1.,1.25]])
    s=scores(y,p)
    np.testing.assert_allclose(s[2:],[35.,25.,25.])
    ns={'np':np}
    functions(ROOT/'track_cell30/rounds/flow_band_training_weekday_20261109/conditional.py',['median'],ns)
    v=np.array([1.,100.])[:,None,None]; mass=np.array([.6,.4])[:,None,None]
    action=float(ns['median'](v,mass,np.ones((1,1)))[0,0])
    assert abs(action-40.6)<1e-10
    result={'source_contracts':c,'historical_formal_r60_r61_mismatch_confirmed':True,
            'midnight_weights':np.concatenate(w,axis=1).tolist(),
            'scoring_test':{'scores':keyed(s),'expected_MAPE_and_masks':[35.,25.,25.],'pass':True},
            'median_counterexample':{'interpolated_action':action,'absolute_risk':float((mass*abs(v-action)).sum()),'discrete_optimum_action':1.,'optimal_risk':39.6},
            'limitations':['Source mismatch does not establish the bytes of a scored file or the score of a fix.','Mathematical median counterexample is not a competition gain.','No raw Sunday values loaded; no legacy top-level code imported.'],
            'official_submissions_used':0,'new_training':False}
    write(out,result)
    print('S0 scoring, median and source contract checks passed; no performance upgrade claimed.')

if __name__=='__main__': main()
