"""Pre-register a bounded signed correction; this is not a new forecasting algorithm."""
from pathlib import Path
import sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'innovation_20261018'));import common as c
def main():
    assert not (ROOT/'protocol.json').exists();source=P/'foundation_sundial_20261018';configs=['raw_c288','log1p_c288','raw_c576','log1p_c576'];names=[n+'_'+d for n in configs for d in ['mean','median']]
    files=[source/'runs/forecasts'/n/f'{o}.{suffix}' for n in names for o in c.DEV for suffix in ['npy','json']]
    files += [source/'protocol.json',source/'source_registration.json',source/'runs/model_verification.json',source/'runs/independent_audit.json']
    paths=[P/f'{folder}/{o}.npy' for folder in ['accuracy_seed_next/runs/objective_blend/equal_average','foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'] for o in c.DEV]
    c.write_json(ROOT/'protocol.json',dict(created_unix=time.time(),data=c.Data().fingerprint,DEV=c.DEV,CONF=c.CONF,final=1728,structures=names,
        anchor='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',target='accuracy_seed_next/runs/objective_blend/equal_average',
        prediction='p=g+alpha*clip(g/(g+1e6)*(q-g),-.5g,.5g)+cal*g',bounds=dict(alpha=[-.6,.6],cal=[-.005,.005]),prediction_bound=[.695,1.305],
        penalty='.001*alpha^2+.01*cal^2; matched control .01*cal^2',objective='Mean15DEV original-target ratios + fixed penalty',
        optimizer=dict(method='SLSQP',start=[0,0],analytic_gradient=True,maxiter=300,ftol=1e-11),
        matrix=dict(experts=8,excludes=[None,0,1,2,3,4],fits=48,matched_controls=6),
        protected_ratio=.9999,protected_gain_percent=.01,ratio_tolerance=1e-8,
        constraints='EachDEVfoldmetric relative to BOTH target/published <=1.02. Each protected metric DEVmean relative published<=.9999; protect all5 or each4.',
        selection='Validoptimizer+constraints; BOTH references >=4 actualmeanmetric gains, majorityfoldmean gains, positiveoverallmean, maxfoldmetric retreat<=2% withratio tolerance1e-8. Prefer5publishedmeans. Freeze<=2distinct:best5 thenbestmean, rank originaltarget mean gain rounded7percent decimals then coefficientnorm,name. Controls diagnostic only.',
        confirmation='Only selected configs onceCONF/final afterDEVfreeze. raw_c288 can reuse immutable strict_four raw native384draws with source/input/RNG hash verification, then floor0 and original mean/NumPy median (NOT floor1 riskdecode). Other selected configs require original fixed Sundial generator after GPU handover. NoCONF-driven model/weight changes.',
        seed_policy='Use pooled42/1903/2026 each128draws,384total beforemean/median; never choose seed. Fixed-coefficient perseed diagnostic only if selected.',
        prior_signed_experiment='fusion_mean_next used signed log corrections of old trees/cycle and olderquantile15 anchor [-.15,.25]. This is a different Sundial flow-domain capped direction, publishedanchor andstrictpositiveprotectedmargin, not an invention ofnegativeweights.',
        motivation='Original Sundial nonnegative boundedfits returnedzero; new DEV-derived hypothesis permits reversing a capped observable forecast discrepancy. This is an empirical calibration, not a convexensemble, control-variate unbiased guarantee, or reproduction ofthe cited estimators.',
        historical_windows_previously_exposed=True,independent_blind_validation=False,official_submission=False,GPU_current_owner='pure_lstm; thisDEV isCPUonly',
        source_sha256={p.relative_to(P).as_posix():c.sha(p) for p in files},development_input_sha256={p.relative_to(P).as_posix():c.sha(p) for p in paths},
        prior_evidence_sha256={f'fusion_mean_next/{n}':c.sha(P/'fusion_mean_next'/n) for n in ['protocol.json','README.md']},
        primary_sources=['https://www.sciencedirect.com/science/article/pii/S0169207021001242','https://arxiv.org/abs/2308.15384','https://arxiv.org/abs/2205.04216']))
    print('REGISTERED',c.sha(ROOT/'protocol.json'),flush=True)
if __name__=='__main__':main()
