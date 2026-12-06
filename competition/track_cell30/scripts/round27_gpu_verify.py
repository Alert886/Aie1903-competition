"""Independent same-seed retraining and fresh-object checkpoint inference."""
import round27_specialists as sp
from round27_specialists import *
def main():
    original=sp.OUT;sp.OUT=original/'repeatability';sp.ALL=[576]
    sp.train('mae',42)
    for step in [300,600]:
        np.testing.assert_array_equal(np.load(original/f'lstm/mae/s42/576/prediction{step}.npy'),
            np.load(sp.OUT/f'lstm/mae/s42/576/prediction{step}.npy'))
    d=Data();count=0;versions=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0))
    for task in TASKS:
        for seed in [42,1903]:
            runtime(seed);folder=original/f'lstm/{task}/s{seed}/1728'
            checkpoint=torch.load(folder/'weights600.pt',weights_only=True)
            cfg=core.Config(**checkpoint['config']);bank=bank_for(d,1728,cfg,task);model=Specialist(cfg,task).cuda()
            model.load_state_dict(checkpoint['state_dict'])
            np.testing.assert_array_equal(infer(model,bank),np.load(folder/'prediction600.npy'));count+=1
            del bank,model;torch.cuda.empty_cache()
    write(original/'gpu_verification.json',dict(independent_same_seed_retraining_exact=True,compared_steps=[300,600],
        formal_checkpoints_loaded_into_fresh_models=count,versions=versions,source=sha(__file__)))
    print('GPU_VERIFIED27',count,'independent repeat exact',flush=True)
if __name__=='__main__':main()
