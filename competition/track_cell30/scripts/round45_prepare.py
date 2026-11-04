"""Record submitted R44 evidence and fix the next small fusion experiment."""
from pathlib import Path
from round33_protocol import ROOT,write,read,sha,METRICS

R44=ROOT.parent/'round44_cell30_R36_weekend_20261104'
OUT=ROOT.parent/'round45_cell30_consensus_fusion_20261104'

def main():
    assert not (OUT/'delivery.json').exists()
    old=[430236.7161,865266.4184,37.6731,31.4132,26.1280]
    new=[429615.3405,865122.4507,37.4055,31.3292,26.1302]
    feedback=dict(source='User-provided official results screenshot; no hidden target values',
        image='C:/Users/poror/AppData/Local/Temp/codex-clipboard-8a46ef81-5360-422f-8b08-abdebe658063.png',
        submitted_at='2026-11-04 01:05:12 Asia/Shanghai',submission_id='83c533b3-256e-4c2b-8e88-719415ba7ee4',
        file='cell30_R44_R36_WEEKEND_ADAPTED.csv',file_sha256=sha(R44/'cell30_R44_R36_WEEKEND_ADAPTED.csv'),
        R36=dict(zip(METRICS,old)),R44=dict(zip(METRICS,new)),difference_R44_minus_R36=dict(zip(METRICS,[b-a for a,b in zip(old,new)])))
    write(R44/'official_feedback_20261104.json',feedback);write(OUT/'official_feedback.json',feedback)
    delivery=read(R44/'delivery.json');delivery['new_official_scores']=feedback['R44'];delivery['official_feedback_file']='official_feedback_20261104.json'
    write(R44/'delivery.json',delivery)
    write(OUT/'plan.json',dict(primary='protected_consensus_boost',anchor='exact submitted R44; retain R36 only as a reference',
        original_seeds=[42,1903,2026],extra_seeds=[1103,3407],origins=[1439,1728],
        training='same paired R44 weekday-base/equal/weekend-head training; only add two seeds',
        models=['R44','five_seed_reestimate','consensus_boost','protected_consensus_boost'],
        consensus='median of five paired weekend-minus-equal predictions; require >=4/5 agreeing and same direction as original R44 shift',
        confidence='agreement-strength times |median|/(|median|+MAD); zero at zero median or disagreement',
        step='add 0.10 * confidence * clip(median_shift, +/-0.20*R36) to R44; <=0.02*R36 extra',
        high_guard='predicted high-risk based on upper quartile of R36 expert pool plus R36 level; suppress extra downshift; extra upshift requires lower-quartile support',
        high_thresholds=[700000,1300000],basis='Known-history R36 true-high signed errors negative in all three original outer windows; not inferred hidden labels',
        evaluation='existing Friday-prefix forced-weekend stress; normal weekday route unchanged; no independent weekend holdout',
        selection='primary specified before extra-seed training and scores; no weight search using portal aggregate scores',
        sunday_is_training=True,official_submission=False))
    src=(ROOT/'round44_weekend_worker.py').read_text(encoding='utf-8')
    replacements={"ROOT=Path('/root/aie1903_round44')":"ROOT=Path('/root/aie1903_round45')",
        'SEEDS=(42,1903,2026)':'SEEDS=(1103,3407)',
        'base_runs=6,adapted_heads=12':'base_runs=4,adapted_heads=8'}
    for a,b in replacements.items():
        assert src.count(a)==1;src=src.replace(a,b)
    (OUT/'extra_seed_worker.py').write_text(src,encoding='utf-8')
    print('R44_OFFICIAL_RECORDED_AND_R45_PLAN_FIXED')

if __name__=='__main__':main()
