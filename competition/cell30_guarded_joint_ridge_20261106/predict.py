import argparse
from pathlib import Path
import pandas as pd
from fusion import predict,verify_manifest

def main():
    parser=argparse.ArgumentParser(description='Replay the saved 289x30 development candidate; no GPU needed.')
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    verify_manifest(args.bundle)
    template=pd.read_csv(args.bundle/'data/test_template.csv')
    template.iloc[:,1:]=predict(args.bundle,1728)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    template.to_csv(args.output,index=False,float_format='%.10f')
    print(str(args.output))

if __name__=='__main__':main()
