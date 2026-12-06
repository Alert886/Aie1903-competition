"""Fixed protocol before any Time-MoE inference or development scoring."""
from pathlib import Path
import sys,json,time,hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'));import common as c
def main():
    assert not (ROOT/'protocol.json').exists();models={}
    for size in ['50M','200M']:
        meta=json.loads((ROOT/'metadata'/f'{size}_model.json').read_text());w=next(x for x in meta['siblings'] if x['rfilename']=='model.safetensors')
        source={p.name:c.sha(p) for p in (ROOT/'checkpoint'/size).iterdir() if p.is_file() and (p.suffix=='.py' or p.name in ['config.json','generation_config.json','README.md'])}
        models[size]=dict(repo='Maple728/TimeMoE-'+size,revision=meta['sha'],license=meta['cardData']['license'],bytes=w['size'],sha256=w['lfs']['sha256'],source_sha256=source)
    p=dict(created_unix=time.time(),data=c.Data().fingerprint,development=c.DEV,confirmation=c.CONF,final=1728,
        models=models,github_commit=json.loads((ROOT/'metadata/github_commit.json').read_text())['sha'],
        configs=[dict(name=f'{size}_{transform}_c{context}',model=size,transform=transform,context=context) for size in ['50M','200M'] for context in [288,576] for transform in ['raw','log1p']],
        inference=dict(dtype='float32',batch_size=16,horizon=289,do_sample=False,use_cache=True,seed=42,deterministic_algorithms=True,attention='eager',TF32=False,CUBLAS_WORKSPACE_CONFIG=':4096:8'),
        normalization='Only the selected historical window: optional log1p float64; NumPy float64 mean and sample std ddof=1, scale=max(std,1e-8); normalized inputs cast float32. Inverse float64 affine, optional float64 expm1 then max(point,0). Overflow/nonfinite fails; no upper clipping or label-selected transform.',
        native_API='Official local-only AutoModelForCausalLM.generate(input[B,context],max_new_tokens=289,do_sample=False,use_cache=True), returns [B,context+289]; preserve exact input prefix and take last289. No quantiles or sampling; no joint/calendar features, no fine-tuning.',
        prediction='p=g+w*g/(g+1e6)*(expert-g)+cal*g; fixed published g; w[0,.6],cal[-.005,.005], penalty .001*w^2+.01*cal^2. Calibration control .01*cal^2.',
        objective_reference='accuracy_seed_next/runs/objective_blend/equal_average',published_anchor='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',
        expert_count=8,fusion_fits=48,matched_calibration_controls=6,excludes=[None,0,1,2,3,4],ratio_tolerance=1e-8,
        objective='Mean15DEV original-target ratios plus fixed penalty; SLSQP zero start analytic gradients maxiter300 ftol1e-11.',
        constraints='EachDEVfoldmetric relative to BOTH original target/published<=1.02; each protected subset mean relative published<=1; all5 or five4subsets.',
        selection='Each reference must show>=4 actual meanmetric gains, lower overallmean, majorityfoldmean gains, maxfoldmetric retreat<=2%; numerical ratio tolerance1e-8. Fivepublishedmeans preferred; freeze<=2 distinct:best5 thenbestmean. Rank originaltarget mean gain rounded7percent decimals, coefficientnorm,name. Controls never selected.',
        confirmation_procedure='Only after nonemptyDEVfreeze: same frozen input/weights onceCONF+1728. NoCONF-driven tuning. Emptyfreeze stops with failure record.',
        checks=['prefix-only normalization and mutatedfuture inputs','CPUactual289 shape','strictsameinputrepeat','GPUfuturemutation on217cells for8configs at720','checkpointreload for8configs at720','step289 exact','canonicalmetrics and gradients','independent normalizedoutput/affine/log restoration','source/checkpoint hashes'],
        environment='Reuse .venv-sundial only after read-only version check (transformers4.40.1,torch2.14.1); no install or shared-environment modification.',
        disclosure='All6 historical windows previously exposed repeatedly/overlap; this is post-confirmation exploratory research, not blind validation. No contest submission or GitHub modification.',
        prior_search='rg case-insensitive Time[-_ ]?MoE/TimeMoE/Maple728 across project py/md/protocol/summary found no prior experiment before this directory.',
        primary_sources=['https://github.com/Time-MoE/Time-MoE','https://huggingface.co/Maple728/TimeMoE-50M','https://huggingface.co/Maple728/TimeMoE-200M','https://arxiv.org/abs/2409.16040'])
    c.write_json(ROOT/'protocol.json',p);print('REGISTERED',c.sha(ROOT/'protocol.json'),flush=True)
if __name__=='__main__':main()
