"""Preregister fixed 2.5B scale comparison before downloading weights or inference."""
from pathlib import Path
import hashlib,json,sys,time,urllib.request
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
REPO='Datadog/Toto-2.0-2.5B';REV='51a2812bbe449437c01b79c0e425ed578f335f5b'
WEIGHT_SHA='dc08942b20751ac906167194d4ca4aa06b4367e80aabe5f1d5153b30b874bdb9';WEIGHT_BYTES=9817176960
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    assert not (ROOT/'protocol.json').exists()
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true',timeout=60) as f:metadata=json.load(f)
    assert metadata['sha']==REV
    info=next(s for s in metadata['siblings'] if s['rfilename']=='model.safetensors');assert info['lfs']['sha256']==WEIGHT_SHA and info['size']==WEIGHT_BYTES
    with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REV}/config.json',timeout=60) as f:config=f.read()
    assert len(config)==598
    (ROOT/'metadata').mkdir(exist_ok=True);(ROOT/'metadata/config.json').write_bytes(config)
    (ROOT/'metadata/official_hf.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    source=PROJECT/'foundation_toto_20261018/run_v2.py';old_protocol=PROJECT/'foundation_toto_20261018/protocol_v2.json'
    data=json.loads(old_protocol.read_text(encoding='utf-8'))['data']
    d=dict(created_unix=time.time(),data=data,development=[720,864,1008],confirmation=[576,1152,1439],final=1728,
        checkpoint=dict(repository=REPO,revision=REV,files={'config.json':dict(bytes=598,sha256=hashlib.sha256(config).hexdigest()),'model.safetensors':dict(bytes=WEIGHT_BYTES,sha256=WEIGHT_SHA)}),
        fixed_input=dict(name='raw_joint_c576',transform='raw',group='joint',context=576,horizon=289,dtype='float32',package='toto-2==2.0.0',seed=42,decode_block_size=None,has_missing_values=False,context_alignment='latest visible floor(length/32)*32 points',quantile_selected=.5,save_all_native_quantiles=True),
        scale_control='Only parameter size changes from original Toto2.0-1B at identical raw joint217variates context576,seed42,FP32,forecast API. No context/transform/quantile search.',
        original_target='accuracy_seed_next/runs/objective_blend/equal_average',published_reference='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',
        source_dependencies_sha256={source.relative_to(PROJECT).as_posix():sha(source),old_protocol.relative_to(PROJECT).as_posix():sha(old_protocol),'foundation_toto_scale_20261018/register.py':sha(__file__)},
        structures=['component_replace','independent'],excludes=[None,0,1,2,3,4],fits=12,calibration_controls=6,ratio_tolerance=1e-8,
        component_replace='b=oldtarget,pub=published,qsmall=Toto1Bmedian,qbig=Toto2.5Bmedian; d=.5434514105979565*b/(b+1e6)*(qbig-qsmall). p=pub+alpha*d+cal*pub;alpha[0,1],cal[-.005,.005],additionalalpha<=1+cal. Equivalently p=(1-alpha+cal)*pub+alpha*swapbig;swapbig=1.0032131000782567*b+.5434514105979565*b/(b+1e6)*(qbig-b). Nonnegative without clipping.',
        independent='d=pub/(pub+1e6)*(qbig-pub). p=pub+w*d+cal*pub;w[0,.6],cal[-.005,.005],nonnegativewithoutclipping.',
        objective='Originaltarget DEVmeanfive ratios+.001*coefficient^2+.01*cal^2. Calibrationcontrols .01*cal^2. SLSQP zero initialization,analyticgradient,maxiter300,ftol1e-11.',
        constraints='EveryDEVfoldmetric vs originaltarget and published<=1.02;protectedmeanmetrics vs published<=1. Sixsets all5 or each4subset. consistent ratio tolerance1e-8.',
        selection='Bothreferences>=4actualmeanmetricwins>1e-8ratio,majorityDEVfoldmeansimprove,meanerrorfalls,2percentguards. Prefer5means vs published. Freeze<=2 distinct:best5 thenbestmean;rank originaltargetmeanerror,coefficientnorm,name. Calibrationcontrols diagnostic.',
        staging='Protocol now beforeweightdownload. Final runtime/scoring source hashes bound in source_registration.json before any new2.5BDEVpredictions. GPUlaunch requires parent scheduling release. DEVselection and freeze beforeonceCONF/final;emptyfreeze stops.',
        verification='OfficialcheckpointSHA,identical1Binputbytes,componentalpha0and1endpoints,nonnegativelinearconstraint,canonicalmetricsanalyticgradient,prefixfuturemutationincluding289thstep,save/reloadrepeatnumericalcheck,finalofficialCSVifcandidate.',
        historical_disclosure='Repeated oldCONFexposure,overlappinghistoricalwindows;this is post-confirmation scale exploration,not independentblindvalidation. No claim from externalleaderboards substitutes localtest.',
        exclude_delivery=['checkpoint','pretrainedweights','remote_session.py','.!!!*','__pycache__'],no_automatic_publication=True)
    (ROOT/'protocol.json').write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('REGISTERED',sha(ROOT/'protocol.json'),'CONFIG',hashlib.sha256(config).hexdigest(),flush=True)
if __name__=='__main__':main()
