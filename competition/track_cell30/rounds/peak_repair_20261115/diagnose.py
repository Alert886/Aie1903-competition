"""Diagnostic labels are never used to build forecast-time routing rules."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from asymmetric import P,OLD,OS,H,EVAL,resolved,middle,evaluate


def main():
    df=pd.read_csv(OLD/'inputs/weekday.csv');y=df.iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));rows=[]
    for o in EVAL:
        b=bank[f'latest_{o}'];p=middle(o,bank,y);yt=y[o-290:o-290+H];q=bank[f'quantiles_{o}'];d=p-b
        delta=2*(b-yt)*d+d*d
        np.testing.assert_allclose(delta,(p-yt)**2-(b-yt)**2,atol=.1,rtol=1e-9)
        for h,c in np.ndindex(b.shape):
            rows.append(dict(origin=o,h=h,cell_index=c,cell_column=str(df.columns[c+1]),timestamp=df.iloc[o-290+h,0],y=float(yt[h,c]),base=float(b[h,c]),p=float(p[h,c]),delta=float(d[h,c]),q90=float(q[18,h,c]),q99=float(q[20,h,c]),change=float(delta[h,c]),mae_change=float(abs(p[h,c]-yt[h,c])-abs(b[h,c]-yt[h,c]))))
    f=pd.DataFrame(rows);f['hour']=pd.to_datetime(f.timestamp).dt.hour;N=len(f)
    def agg(mask):
        r=f.loc[mask];return {'n':len(r),'mse_contribution':float(r.change.sum()/N),'mae_contribution':float(r.mae_change.sum()/N),'mean_delta':float(r.delta.mean()) if len(r) else 0}
    result={'denominator':N,'all':agg(f.y>0),'true_ge3m':agg(f.y>=3e6),'subsets':{},'by_cell':{},'by_hour':{}}
    for name,mask in [('peak_delta_negative',(f.y>=3e6)&(f.delta<0)),('peak_delta_positive',(f.y>=3e6)&(f.delta>0)),('peak_actual_gt_q99',(f.y>=3e6)&(f.y>f.q99)),('peak_base_lt3m',(f.y>=3e6)&(f.base<3e6)),('all_delta_negative',f.delta<0),('all_delta_positive',f.delta>0)]:result['subsets'][name]=agg(mask)
    for cell in df.columns[1:]:result['by_cell'][str(cell)]=agg((f.y>=3e6)&(f.cell_column==str(cell)))
    for hour in range(24):result['by_hour'][str(hour)]=agg((f.y>=3e6)&(f.hour==hour))
    result['top_errors']=f.sort_values('change',ascending=False).head(20).to_dict('records')
    result['scope']='Attribution only. Actual target cohorts and ranking of Cells/hours must not become oracle inference gates.'
    (P/'anatomy.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    ds={}
    for o in OS:
        d=middle(o,bank,y)-bank[f'latest_{o}'];ds[o]=np.stack([np.maximum(d,0),np.minimum(d,0)],-1)
    checks={}
    for o in EVAL+[1728]:
        ix,ch=resolved(o);bb=np.stack([bank[f'latest_{s}'][h] for s,h in ch]);dd=np.stack([ds[s][h] for s,h in ch]);ev=evaluate(y[np.array(ix)-290],bb,dd)
        gain,jac=ev(np.zeros(2));old,_=ev(np.ones(2));floor=np.maximum(old,0);floor[1]=0
        lp=linprog([0,0],A_ub=-jac,b_ub=gain-floor,bounds=[(0,2)]*2,method='highs')
        checks[str(o)]={'necessary_linearized_feasible':bool(lp.success),'status':lp.status,'message':lp.message,'jacobian_at_zero':jac.tolist(),'floor':floor.tolist()}
    checks['interpretation']='Gain is concave in the two coefficients, so g(w)<=g(0)+J(0)w. Infeasibility of this necessary linear upper-bound problem rules out the bounded two-global-coefficient repair to numerical precision; it does not rule out other features/models.'
    (P/'asymmetric_feasibility.json').write_text(json.dumps(checks,indent=2))
    print('Peak damage fraction from parent<3m:',result['subsets']['peak_base_lt3m']['mse_contribution']/result['true_ge3m']['mse_contribution'])
    print('Anatomy and two-coefficient feasibility diagnostic saved.')


if __name__=='__main__':main()
