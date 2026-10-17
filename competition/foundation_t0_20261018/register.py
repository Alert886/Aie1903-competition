"""Register one bounded t0-gamma family experiment before model inference."""
from pathlib import Path
import sys,time,json
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'))
import common as c
CONFIGS=[dict(name=f'raw_{group}_c576_calendar{int(calendar)}',group=group,context=576,calendar=calendar) for group in ['uni','joint'] for calendar in [False,True]]
def main():
    assert not (ROOT/'protocol.json').exists()
    m=json.loads((ROOT/'metadata/summary.json').read_text(encoding='utf-8'))
    c.write_json(ROOT/'protocol.json',dict(created_unix=time.time(),data=c.Data().fingerprint,development=c.DEV,confirmation=c.CONF,final=1728,configs=CONFIGS,
        source_commit=m['source_commit'],source_archive_sha256=m['source_archive_sha256'],runtime='tfc-t0==0.6.0',license='Apache-2.0',
        checkpoint=dict(repo='theforecastingcompany/t0-gamma',revision=m['model_revision'],files={'config.json':dict(bytes=544,sha256=m['config_sha256']),'model.safetensors':dict(bytes=1022492908,sha256='1603e255629be22ea45518b502f16c55d06821c7090a1a851673e779e9c245a6')}),
        inference=dict(seed=42,dtype='float32',horizon=289,uni_batch=32,quantiles=[.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99],trim_leading_missing=True,symmetric_averaging=True,clip_nonnegative=True,snap_integers=True),
        inputs='Only values[origin-576:origin]. uni context[B,1,576]; joint context[1,217,576]. Optional covariates[B,2,865] are sin/cos of minute-of-day computed from known timestamps. No future target values or future other-cell truth. Future289 starts exactly at origin; no padding target values into context.',
        outputs='Preserve all native21 quantiles as [217,21,289], fit only native .5. No quantile/config additions after CONF.',
        objective_reference=c.BASE.relative_to(PROJECT).as_posix(),published_anchor='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',
        fits=24,matched_calibration_controls=6,excludes=[None,0,1,2,3,4],ratio_tolerance=1e-8,
        prediction='p=published + w*published/(published+1e6)*(t0_median-published) + cal*published. w[0,.6],cal[-.005,.005]. Convex correction plus bounded calibration guarantees p>=.395*published.',
        objective='Mean15DEV ratios vs originaltarget+.001*w^2+.01*cal^2. SLSQP zero initial,analytic gradients,maxiter300,ftol1e-11.',
        constraints='Each DEVfoldmetric relative to originaltarget AND published<=1.02. Six protected subsets:all5 or each4; their DEVmean ratios relative published<=1. Feasibility/actual improvement ratio tolerance1e-8 consistently.',
        selection='Both references require at least4 actual metricmean improvements, positiveoverallmean, majorityfoldmeans improved, singlefoldmetric retreat<=2%. Prefer published5mean improvements. Freeze at most2 distinct predictions:best5 then bestmean; rank originaltarget meanerror rounded7percent decimals,coefficient norm,name. Controls diagnostic only.',
        confirmation_procedure='Freeze DEV recipes before CONF. Only nonempty freeze runs once CONF and final with fixed selected input configurations; never refit or switch using CONF.',
        disclosure='New family exploration after multiple previous CONF failures. All six windows previously exposed and overlapping; not independent blind evaluation. No contest submission. Prior t0 paper describes alpha/beta; gamma configuration is pinned to current official repo/model card, not assumed paper benchmark performance.',
        checks=['future target mutation including step289','known calendar independent of values','21 native quantiles and exact median index','checkpoint reload','canonical metric/analytic gradient','full model/config/source and input hashes'],
        environment='Independent .venv-t0 with pinned minimal packages; read-only .pth access to existing torch dependencies. Do not upgrade old environments. GPU scheduled serially.',
        primary_sources=['https://github.com/theforecastingcompany/tfc-t0','https://huggingface.co/theforecastingcompany/t0-gamma','https://arxiv.org/abs/2609.24559']))
    print('REGISTERED',c.sha(ROOT/'protocol.json'),flush=True)
if __name__=='__main__':main()
