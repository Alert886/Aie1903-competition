import argparse
from pathlib import Path
import pandas as pd
from model import predict,verify_bundles

def main():
    p=argparse.ArgumentParser();p.add_argument('--upgrade',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();verify_bundles(args.upgrade,args.previous)
    y=pd.read_csv(args.previous/'data/train.csv').iloc[:,1:].to_numpy(float)
    table=pd.read_csv(args.previous/'data/test_template.csv');table.iloc[:,1:]=predict(args.upgrade,args.previous,1728,y)
    args.output.parent.mkdir(parents=True,exist_ok=True);table.to_csv(args.output,index=False,float_format='%.10f')
    print(str(args.output))
if __name__=='__main__':main()
