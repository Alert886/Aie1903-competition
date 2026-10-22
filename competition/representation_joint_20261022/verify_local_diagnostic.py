"""Recompute the saved first-order diagnostic, without generating candidates."""
import numpy as np
from scipy.optimize import linprog
import common as c
from fit import Score

def main():
    c.guard()
    expected=c.read(c.ROOT/'local_feasibility_diagnostic.json')['rows']
    i=0
    for control in [False,True]:
        score=Score('joint',control)
        _,jac=score.calc(np.zeros(score.k))
        objective=jac.mean((0,1))
        for excluded in c.EXCLUDES:
            protected=[j for j in range(5) if j!=excluded]
            a=np.vstack([jac.mean(0)[protected],np.r_[np.ones(score.k-1),0.]])
            b=np.r_[np.zeros(len(protected)),1.]
            result=linprog(objective,A_ub=a,b_ub=b,bounds=[(0,1.)]*(score.k-1)+[(-.005,.005)],method='highs')
            row=expected[i];i+=1
            assert result.success and row['success'] and row['control']==control and row['excluded']==excluded
            np.testing.assert_allclose(result.fun,row['directional_objective'],rtol=0,atol=1e-10)
    print('PASS: 12 local feasible-descent diagnostics; no new fit or CONF.')

if __name__=='__main__':main()
