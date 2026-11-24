import sys,shutil,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch01'))
from common import read,write
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for o in (861,1150):
        src=HERE.parent/'batch34/repair01/inputs'/f'{o}.npz';m=read(src.with_suffix('.json'));assert sha(src)==m['input_sha256']
        dest=HERE/'inputs'/f'{o}.npz'
        if dest.exists():raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True);shutil.copyfile(src,dest)
        write(dest.with_suffix('.json'),{**m,'plan_sha256':sha(HERE/'PREDECLARED.json')})
    core=HERE.parent/'batch34/repair01/run_remote.py';shutil.copyfile(core,HERE/'lora_core34.py')
    write(HERE/'CORE_REUSE.json',{'source_sha256':sha(core),'copy_sha256':sha(HERE/'lora_core34.py'),
        'target_phase_functions_unchanged':True,'WEIGHTS_rebound_per_origin_to_auxlearned_warmbase':True})
    shutil.copyfile(HERE.parent/'batch39/source_reference.json',HERE/'source_reference.json')
    write(HERE/'SETUP_TERMINAL.json',{'status':'complete','runtime_reused':'/root/aie1903/roadmap_cell30_batch34_20261112/env/bin/python',
        'new_dependencies_or_weights_downloaded':False,'existing217packets_reused':True})
    print('Same217packetsand34corefrozen;187aux-onlyphasefollowedby30target-onlyphase.')
if __name__=='__main__':main()
