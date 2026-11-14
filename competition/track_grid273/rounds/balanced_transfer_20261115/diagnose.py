import json
import numpy as np
import pandas as pd
from common import P,OLD,OS,EVAL,H,G,load,score


def main():
    df,y,team,native,balanced=load();assert y.shape==(1438,G) and np.isfinite(y).all() and (y>=0).all()
    ts=pd.to_datetime(df.iloc[:,0]);assert ((ts.diff().dropna()).dt.total_seconds()==300).all()
    official=pd.read_csv(OLD/'exports/grid273_BALANCED_NATIVE_20261114.csv');assert official.columns.tolist()==df.columns.tolist()
    np.testing.assert_allclose(official.iloc[:,1:].to_numpy(float),balanced['p_1728'],rtol=0,atol=1e-7)
    result={'input_shape':list(y.shape),'columns':df.columns.tolist(),'test_timestamps':official.iloc[:,0].tolist(),'first_training_time':str(ts.iloc[0]),'last_training_time':str(ts.iloc[-1]),'zero_fraction':float(np.mean(y==0)),'windows':{}}
    for o in EVAL:
        yy=y[o-290:o-290+H];b=balanced[f'p_{o}'];gp=team[f'{o}_GPU1'];row={'balanced_metrics':score(yy,b).tolist(),'gpu1_metrics':score(yy,gp).tolist()}
        for name,value in [('actual',yy),('forecast',b)]:
            rows={}
            for lo,hi in [(0,1),(1,1e4),(1e4,1e5),(1e5,1e6),(1e6,np.inf)]:
                m=(value>=lo)&(value<hi);n=int(m.sum());mp=m&(yy>0);m4=m&(yy>=1e4);m5=m&(yy>=1e5)
                rows[str(lo)]={'count':n,'MAE_contribution':float(abs(b-yy)[m].sum()/yy.size),'MSE_contribution':float(((b-yy)**2)[m].sum()/yy.size),'MAPE_contribution':float(100*np.sum(abs(b-yy)[mp]/yy[mp])/np.sum(yy>0)),'mask1e4_contribution':float(100*np.sum(abs(b-yy)[m4]/yy[m4])/np.sum(yy>=1e4)),'mask1e5_contribution':float(100*np.sum(abs(b-yy)[m5]/yy[m5])/np.sum(yy>=1e5))}
            row[name]=rows
        result['windows'][str(o)]=row
    (P/'anatomy.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ['columns','test_timestamps']},indent=2))


if __name__=='__main__':main()
