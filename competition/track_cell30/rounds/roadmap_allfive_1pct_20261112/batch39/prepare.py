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
        'local_recipe_functions_unchanged':True,'only_weights_global_rebound_to_fixed_publicdomain_initialization':True})
    parent=HERE.parent/'batch38';freeze=read(parent/'trained/ADAPTER_FREEZE.json');p=parent/freeze['adapter_path']/'adapter_model.safetensors'
    assert sha(p)==freeze['sha256'] and read(parent/'selection.json')['public_screen_passed'] and not read(parent/'selection.json')['eligible_before1439']
    write(HERE/'PUBLIC_PARENT.json',{'remote_adapter':'/root/aie1903/roadmap_cell30_batch38_20261112/'+freeze['adapter_path'],
        'adapter_sha256':freeze['sha256'],'public_training_steps':300,'public_training_repeated':False,
        'public_corpus_sha256':read(parent/'PUBLIC_DATA_QUALITY.json')['corpus_sha256'],
        'parent_privateFIT_failed':True,'parent_public_screen_passed':True})
    shutil.copyfile(parent/'source_reference.json',HERE/'source_reference.json')
    shutil.copyfile(parent/'SETUP_TERMINAL.json',HERE/'SETUP_TERMINAL.json')
    print('Matched34localpackets/recipe; fixed38publiclearnedinitialization only, no newdataset/stepsweep.')
if __name__=='__main__':main()
