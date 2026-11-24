import sys,shutil,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch01'))
from common import read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for o in (861,1150):
        src=HERE.parent/'batch33/inputs'/f'{o}.npz';m=read(src.with_suffix('.json'));assert sha(src)==m['input_sha256']
        dest=HERE/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True);shutil.copyfile(src,dest)
        write(dest.with_suffix('.json'),{**m,'plan_sha256':sha(HERE/'PREDECLARED.json'),'private_data_not_used_for_newtraining':True})
    core=HERE.parent/'batch34/repair01/run_remote.py';shutil.copyfile(core,HERE/'lora_core34.py')
    write(HERE/'CORE_REUSE.json',{'source_sha256':sha(core),'copy_sha256':sha(HERE/'lora_core34.py'),
        'actually_reused':['Capture','LoRAconfig','canonicalinferenceutilities'],
        'old_physical_task_risk_terms_not_called':True,'native_quantile_pretraining_only':True})
    shutil.copyfile(HERE.parent/'batch33/source_reference.json',HERE/'source_reference.json')
    print('Privatepackets copiedbutnotusedfortraining;publicmetadataandnewparentfunction frozenbeforeanytraining.')
if __name__=='__main__':main()
