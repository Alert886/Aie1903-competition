"""Apply a frozen arithmetic forecast weight to two strictly aligned candidate CSVs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--foundation',type=Path,required=True);parser.add_argument('--lstm',type=Path,required=True)
    parser.add_argument('--lstm-weight',type=float,default=.05);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not 0<=args.lstm_weight<=1: raise ValueError('Weight must lie in [0,1]')
    if args.output.exists(): raise FileExistsError('Refuse to overwrite an existing candidate')
    f=pd.read_csv(args.foundation); l=pd.read_csv(args.lstm)
    columns=['timestamp']+[f'Cell_{i:03}' for i in range(1,218)]
    if f.shape!=(289,218) or l.shape!=f.shape or f.columns.tolist()!=columns or l.columns.tolist()!=columns:
        raise ValueError('Expected timestamp plus 217 cells, exactly 289 rows')
    ft=pd.DatetimeIndex(pd.to_datetime(f.timestamp));lt=pd.DatetimeIndex(pd.to_datetime(l.timestamp))
    expected=pd.date_range('2024-12-06 23:00',periods=289,freq='5min')
    if not ft.as_unit('ns').equals(lt.as_unit('ns')) or not ft.as_unit('ns').equals(expected.as_unit('ns')):
        raise ValueError('Forecast timestamps do not match the official horizon')
    a=f[columns[1:]].to_numpy();b=l[columns[1:]].to_numpy()
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a<0).any() or (b<0).any():raise ValueError('Invalid predictions')
    result=f.copy();result[columns[1:]]=(1-args.lstm_weight)*a+args.lstm_weight*b
    args.output.parent.mkdir(parents=True,exist_ok=True);result.to_csv(args.output,index=False)
    print('SAVED_WITHOUT_SUBMISSION',args.output)
if __name__=='__main__':main()
