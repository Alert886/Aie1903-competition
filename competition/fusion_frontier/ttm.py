"""Additional pretrained branch, explicitly separate from scratch models."""
import os,time,argparse,importlib.metadata as md
from common import *
sys.path.insert(0,str(ROOT/'vendor'))
os.environ['HF_ENDPOINT']='https://hf-mirror.com'
os.environ['HF_HUB_ETAG_TIMEOUT']='20'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='30'
import torch
from huggingface_hub import HfApi,snapshot_download
from tsfm_public import TinyTimeMixerForPrediction

def main():
    p=argparse.ArgumentParser();p.add_argument('--origins',nargs='+',type=int,default=DEV);a=p.parse_args()
    repository='ibm-granite/granite-timeseries-ttm-r2';branch='512-336-r2'
    dest=ROOT/'runs/ttm';dest.mkdir(parents=True,exist_ok=True)
    revision_file=dest/'revision.json'
    if revision_file.exists():revision=read_json(revision_file)['commit']
    else:
        revision=HfApi(endpoint=os.environ['HF_ENDPOINT']).model_info(repository,revision=branch).sha
        write_json(revision_file,{'repository':repository,'branch':branch,'commit':revision,'official_card':'https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2','download_mirror':os.environ['HF_ENDPOINT']})
    local=snapshot_download(repository,revision=revision,allow_patterns=['*.json','*.safetensors'],local_dir=ROOT/'models/ttm',endpoint=os.environ['HF_ENDPOINT'])
    with Budget(BASE/'runs/main/budget.json','search') as budget:
        torch.set_num_threads(4);torch.manual_seed(42);model=TinyTimeMixerForPrediction.from_pretrained(local,local_files_only=True).float().cuda().eval()
        assert model.config.context_length==512 and model.config.prediction_length>=289
        data=Data();torch.cuda.reset_peak_memory_stats()
        for o in a.origins:
            budget.check();history=data.values[:o];start=time.perf_counter();preds={}
            for transform in ['raw','log']:
                z=history if transform=='raw' else np.log1p(history)
                mean=z.mean(0);std=np.maximum(z.std(0),.1)
                x=torch.tensor(((z[-512:]-mean)/std).T[:,:,None],dtype=torch.float32,device='cuda')
                with torch.inference_mode():
                    pred=model(past_values=x).prediction_outputs
                assert tuple(pred.shape)==(217,336,1),tuple(pred.shape)
                array=pred[:,:289,0].cpu().numpy().T*std+mean
                if transform=='log':array=np.expm1(np.clip(array,0,25))
                preds[transform]=np.maximum(array,0)
                assert np.isfinite(preds[transform]).all()
                np.save(dest/f'{transform}_{o}.npy',preds[transform])
            write_json(dest/f'{o}.json',{'origin':o,'data':data.fingerprint,'history_sha256':hashlib.sha256(history.tobytes()).hexdigest(),
                'source':sha(__file__),'weights':{p.name:sha(p) for p in Path(local).glob('*') if p.is_file()},'seconds':time.perf_counter()-start,
                'parameters':sum(p.numel() for p in model.parameters()),'peak_bytes':torch.cuda.max_memory_allocated(),
                'versions':{x:md.version(x) for x in ['granite-tsfm','torch','transformers']}})
            print('TTM',o,'COMPLETE',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()
