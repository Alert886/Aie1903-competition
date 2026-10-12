import subprocess,time,sys
from common import *
with Budget(BASE/'runs/main/budget.json','baseline') as budget:
    for o in [720,1008]:
        for mode in ['fit','score']:
            p=subprocess.Popen([sys.executable,str(ROOT/'baseline_extension.py'),mode,'--origin',str(o)])
            while p.poll() is None:
                try:budget.check()
                except BaseException:p.terminate();p.wait();raise
                time.sleep(1)
            if p.returncode:raise RuntimeError((o,mode,p.returncode))
        path=ROOT/f'runs/reference/{o}_predictions.npz'
        assert sha(path)==read_json(ROOT/f'runs/reference/{o}.json')['prediction_sha256']
        a=np.load(path);np.testing.assert_array_equal(a['base'],cache('fusion',o))
        target=ROOT/f'runs/reference/{o}.npy';np.save(target,a['candidate'])
        # Keep the complete original score record and add its array identity.
        report=read_json(target.with_suffix('.json'));report['sha256']=sha(target);write_json(target.with_suffix('.json'),report)
print('BASELINE_COMPLETE',flush=True)
