"""One transparent same-problem backend replication after numerical failure."""
import sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import solve

def main():
    out=HERE/'scs_replication'
    if out.exists():raise FileExistsError(out)
    assert (HERE/'NUMERICAL_REPLICATION_PLAN.json').exists()
    out.mkdir();source=(HERE/'solve.py').read_text(encoding='utf-8')
    old="problem.solve(solver=cp.CLARABEL,warm_start=False,canon_backend='SCIPY',verbose=False,max_iter=200,tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9)"
    new="problem.solve(solver=cp.SCS,warm_start=False,canon_backend='SCIPY',verbose=False,max_iters=100000,eps_abs=1e-9,eps_rel=1e-9,normalize=True)"
    assert source.count(old)==1
    patched=source.replace(old,new)
    (out/'fit_inputs.npz').write_bytes((HERE/'fit_inputs.npz').read_bytes())
    (out/'solve_scs_exact_problem.py').write_text(patched,encoding='utf-8')
    (out/'REPLICATION_IDENTITY.json').write_text(json.dumps({'original_source_sha256':hashlib.sha256(source.encode('utf-8')).hexdigest(),
        'only_replacement':{'old':old,'new':new},'same_input_sha256':hashlib.sha256((HERE/'fit_inputs.npz').read_bytes()).hexdigest()},indent=2),encoding='utf-8')
    namespace={'__name__':'replicated_joint_solver','__file__':str(out/'solve_scs_exact_problem.py')}
    exec(compile(patched,str(out/'solve_scs_exact_problem.py'),'exec'),namespace)
    namespace['main']()

if __name__=='__main__':main()
