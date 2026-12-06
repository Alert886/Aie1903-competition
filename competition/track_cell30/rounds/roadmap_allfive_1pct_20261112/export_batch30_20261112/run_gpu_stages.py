"""Sequential fixed-recipe formal-origin inference/fits, no website actions."""
import json,subprocess,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    jobs=[('cisco','/root/aie1903/cisco_forecast_20261111/env311/bin/python'),
        ('error','/root/aie1903/cisco_forecast_20261111/env311/bin/python'),
        ('pfn','/root/aie1903/tabpfn2_20261111/env/bin/python')]
    records=[]
    for name,python in jobs:
        folder=HERE/name;assert (folder/'inputs/1728.npz').exists()
        if (folder/'TERMINAL.json').exists():raise FileExistsError('Stage already attempted: '+name)
        start=time.monotonic();p=subprocess.Popen([python,'-u',str(folder/'run_remote.py')],cwd=str(folder))
        write(HERE/'CURRENT_CHILD.json',{'stage':name,'pid':p.pid,'interpreter':python})
        code=p.wait();terminal=json.loads((folder/'TERMINAL.json').read_text()) if (folder/'TERMINAL.json').exists() else None
        records.append({'stage':name,'returncode':code,'seconds':time.monotonic()-start,'terminal':terminal})
        write(HERE/'STAGES.json',records)
        assert code==0 and terminal and terminal['status']=='complete',(name,code,terminal)
        if name=='cisco':
            code="import numpy as np;from pathlib import Path;p=Path('trained/1728_training_cache.npz');z=np.load(p,allow_pickle=False);keys=['label_rows_weekday','cells','context_cuts','val_label_rows_weekday'];np.savez_compressed('trained/1728_training_indices.npz',**{k:z[k] for k in keys})"
            subprocess.run([python,'-c',code],cwd=str(folder),check=True)
    write(HERE/'TERMINAL.json',{'status':'complete','stages':records,'new_outer_weights_fit':False,'official_submission':False})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'TERMINAL.json',{'status':'failed','error':repr(e),'traceback':traceback.format_exc(),'official_submission':False});raise
