"""One finite Sundial sampling experiment, registered before downloads/inference."""
from pathlib import Path
import sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'))
import common as c
def main():
    assert not (ROOT/'protocol.json').exists()
    configs=[dict(name=f'{transform}_c{context}',transform=transform,context=context) for context in [288,576] for transform in ['raw','log1p']]
    sources={'configuration_sundial.py':'1a79b4265d7a7feabb1fadc336c2c7580157ededd7cc58655f007213447eb7e4','flow_loss.py':'fb33d3c3988015124c9f4e05728127d85afee8b416930c0e6d5097e4ced2ecf8','ts_generation_mixin.py':'789577dafbd9605d4c1b2d8930ff2861277090b004b6e7ddef6011b79444942e','modeling_sundial.py':'4a7ce7defa6578d0ae84593587d164afb933cfa6e52aee53f709f236b00b85e4','config.json':'173dd40c0a7e08a71b660110fd6334ee85eb9f6ce6f30df0a6cbaea3bb1ff3b4','generation_config.json':'d90f7f1d9ef012f9ec0bd76fdf42e6979d086f157d65910b3b273edfb100e748'}
    c.write_json(ROOT/'protocol.json',dict(created_unix=time.time(),data=c.Data().fingerprint,development=c.DEV,confirmation=c.CONF,final=1728,configs=configs,
        model=dict(repo='thuml/sundial-base-128m',revision='3212e42564493f520593e5414af4367fc4b49226',license='Apache-2.0',github_commit='3ef03b8c3804f64a506e57101a173470040aaece',bytes=513341448,sha256='414435b508391f92afadd2aaeec418c806776aeccbce12e638d73a139ca5ca78',reviewed_source_sha256=sources),
        inference=dict(seeds=[42,1903,2026],samples_per_seed=128,pooled_samples=384,dtype='float32',batch_size=8,horizon=289,revin=True,sampling_steps=50,use_cache=True,deterministic_algorithms=True,SDPA_backend='MATH',TF32=False,CUBLAS_WORKSPACE_CONFIG=':4096:8'),
        sampling='Only independent univariate series, never joint/calendar. For each fixed seed, config, origin and fixed batch start index, reset CPU and CUDA RNG with seed+1000003*origin+1009*start_cell (same common random numbers across input configs). Model loading occurs before reseeding. Preserve [217,128,289] raw model-domain samples per seed. Do not choose random seed.',
        point_decisions=['mean','median'],transform='raw: project every draw with max(x,0). log1p: expm1 in float64 per draw, fail on overflow/nonfinite, then max(x,0). Pool all three seeds in original traffic space and take mean or NumPy median. No upper clipping or label-based threshold. Also save each seed mean/median as diagnostic only.',
        prediction='p=g+w*g/(g+1e6)*(expert-g)+cal*g; published g fixed. w[0,.6],cal[-.005,.005]. Penalty .001*w^2+.01*cal^2. Calibration control penalty .01*cal^2.',
        objective_reference=c.BASE.relative_to(PROJECT).as_posix(),published_anchor='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',
        expert_count=8,fusion_fits=48,matched_calibration_controls=6,excludes=[None,0,1,2,3,4],ratio_tolerance=1e-8,
        objective='Mean15DEV original-target error ratios plus fixed regularizer. SLSQP zero start, analytic gradients,maxiter300,ftol1e-11.',
        constraints='Every DEVfoldmetric relative to original target AND published <=1.02. Protected subset DEVmeans relative published<=1; all5 or each4. Numerical feasibility/actual improvement tolerance1e-8ratio.',
        selection='Both references require >=4 actually improved means, majorityfoldmeans improved, overallmean lower, worstsinglefoldmetric retreat<=2%. Five published means preferred. Freeze max2 distinct candidates:best5 then bestmean. Rank originaltarget meanerror rounded7percent decimals, coefficient norm,name. Calibrationcontrol never eligible. Seeds are pooled before any selection.',
        confirmation_procedure='Only nonempty DEVfreeze permits once CONF and final with fixed selected input configs,384draws and frozen coefficients. Single-seed results are sensitivity only, never replacement selection.',
        checks=['runtime shape[B,128,289]','future mutation with identical RNG resets','checkpoint reload same RNG','native source hashes and local-only loading','canonical metrics and analytic gradients','step289 index','finite inverse transform','no seed selection'],
        environment='New .venv-sundial with transformers4.40.1,huggingface-hub0.24.7,tokenizers0.19.1. Read-only .pth torch dependencies; no previous environment modification. Pinned custom source inspected then local load with trust_remote_code.',
        compute='GPU scheduled after pure agent release; single5090,maximum60minutes first round. CPU preprocessing/scoring separate. No fine-tuning.',
        disclosure='All six historical windows previously exposed repeatedly and overlap; post-confirmation exploration, not blind independent validation. No official competition submission. Earlier 64-draw/aggregate-first idea was not registered or scored; only this128-perseed/draw-projection protocol applies.',
        primary_sources=['https://github.com/thuml/Sundial','https://huggingface.co/thuml/sundial-base-128m','https://arxiv.org/abs/2502.00816']))
    print('REGISTERED',c.sha(ROOT/'protocol.json'),flush=True)
if __name__=='__main__':main()
