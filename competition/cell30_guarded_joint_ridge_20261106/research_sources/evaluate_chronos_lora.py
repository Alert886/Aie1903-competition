"""Evaluate registered LoRA controls without pooling overlapping schedules."""
from pathlib import Path
import sys
import json
import shutil
import hashlib
import subprocess
import numpy as np
import pandas as pd
import chronos_lora_validation as run

sys.path.insert(0, str(run.OLD/'competition/portal_routes_20261031'))
from round33_protocol import metrics, METRICS

OUT = run.OUT

def score(y,p):
    return dict(zip(METRICS, metrics(y,p).tolist()))

def row(y, predictions, reference, origins, name):
    truth = np.concatenate([y[o:o+run.H] for o in origins])
    pred = np.concatenate([predictions[o] for o in origins])
    control = np.concatenate([reference[o] for o in origins])
    s, b = metrics(truth,pred), metrics(truth,control)
    return dict(model=name, metrics=dict(zip(METRICS,s.tolist())),
        improvement_pct=dict(zip(METRICS,(100*(1-s/b)).tolist())),
        all_five_improved=bool((s<b).all()),
        windows=[dict(origin=o, metrics=score(y[o:o+run.H],predictions[o]),
            improvement_pct=dict(zip(METRICS,(100*(1-metrics(y[o:o+run.H],predictions[o])/metrics(y[o:o+run.H],reference[o]))).tolist()))) for o in origins])

def main():
    state=json.loads((OUT/'execution_state.json').read_text())
    assert state['status']=='predictions_complete'
    assert not (OUT/'evaluation.json').exists(), 'Evaluation is immutable'
    plan=json.loads((OUT/'plan.json').read_text())
    frame=pd.read_csv(run.OLD/'competition/portal_routes_20261031/data/cell30/cell_30_train.csv')
    template=pd.read_csv(run.OLD/'competition/portal_routes_20261031/data/cell30/cell_30_test.csv')
    y=frame.iloc[:,1:].to_numpy(float)
    frozen, adapted = {}, {step:{} for step in run.STEPS}
    integrity=[]
    for origin in run.ORIGINS:
        frozen[origin]=np.load(OUT/f'predictions/{origin}/frozen/quantiles.npy')[4]
        for step in run.STEPS:
            parts=[]
            for seed in run.SEEDS:
                folder=OUT/f'predictions/{origin}/step{step}/s{seed}'
                meta=json.loads((folder/'complete.json').read_text())
                assert meta['max_training_label']<origin and meta['future_mutation_equal']
                assert run.sha(folder/'quantiles.npy')==meta['prediction_sha256']
                assert run.sha(OUT/meta['adapter']/'adapter_model.safetensors')==meta['adapter_sha256']
                assert run.sha(OUT/f'prefixes/prefix_{origin}.csv')==meta['input_sha256']
                parts.append(np.load(folder/'quantiles.npy')[4])
                integrity.append(dict(origin=origin,step=step,seed=seed,checks_passed=True))
            adapted[step][origin]=np.mean(parts,axis=0)
    standalone={}
    seed_rows={}
    for label,origins in [('primary',run.PRIMARY),('supplementary',run.SUPPLEMENTARY)]:
        standalone[label]=[row(y,frozen,frozen,origins,'frozen_chronos')]+[
            row(y,adapted[step],frozen,origins,f'lora{step}_seed_mean') for step in run.STEPS]
        seed_rows[label]=[]
        for step in run.STEPS:
            for seed in run.SEEDS:
                pred={o:np.load(OUT/f'predictions/{o}/step{step}/s{seed}/quantiles.npy')[4] for o in origins}
                seed_rows[label].append(row(y,pred,frozen,origins,f'lora{step}_s{seed}'))
    names=plan['fusions']
    fusions={name:{} for name in names}
    old83=run.OLD/'competition/round83_cell30_sunday16h_upweighted_20261105'
    bases={o:np.load(old83/f'predictions/{o}/c30_r83_sunday16h_grand_pareto.npy') for o in run.PRIMARY}
    formal=pd.read_csv(old83/'submissions/cell30_R83_SUNDAY16H_UPWEIGHTED_GRAND_PARETO.csv')
    bases[1728]=formal.iloc[:,1:].to_numpy(float)
    selection=[]
    for origin in [*run.PRIMARY,1728]:
        b=bases[origin]
        fusions['r83_control'][origin]=b.copy()
        fusions['frozen05'][origin]=np.maximum(.95*b+.05*frozen[origin],1)
        for step in run.STEPS:
            fusions[f'lora{step}_05'][origin]=np.maximum(.95*b+.05*adapted[step][origin],1)
            delta=np.clip(adapted[step][origin]-frozen[origin],-.1*b,.1*b)
            fusions[f'delta{step}_25'][origin]=np.maximum(b+.25*delta,1)
        prior=[o for o in run.PRIMARY if o+run.H<=origin]
        assert all(b>=a+run.H for a,b in zip(prior,prior[1:]))
        chosen='r83_control'
        diagnostics=[]
        if prior:
            truth=np.concatenate([y[o:o+run.H] for o in prior])
            ref=metrics(truth,np.concatenate([bases[o] for o in prior]))
            for name in names[1:-1]:
                ratios=metrics(truth,np.concatenate([fusions[name][o] for o in prior]))/ref
                diagnostics.append(dict(candidate=name,ratios=ratios.tolist(),
                    eligible=bool((ratios[:2]<1).all() and max(ratios)<=1.002)))
            eligible=[r for r in diagnostics if r['eligible']]
            if eligible:
                chosen=min(eligible,key=lambda r:(np.mean(r['ratios'][:2]),r['candidate']))['candidate']
        fusions['causal_selected'][origin]=fusions[chosen][origin].copy()
        selection.append(dict(origin=origin,chosen=chosen,completed_past_origins=prior,
            last_selection_label=max(prior)+288 if prior else None,candidates=diagnostics))
        for name in names:
            path=OUT/f'fusion_predictions/{origin}/{name}.npy'
            path.parent.mkdir(parents=True,exist_ok=True)
            np.save(path,fusions[name][origin])
    fusion_rows=[row(y,fusions[name],bases,run.PRIMARY,name) for name in names]
    chosen_row=fusion_rows[-1]
    dual_wins=sum(all(w['improvement_pct'][k]>0 for k in METRICS[:2]) for w in chosen_row['windows'])
    formal_choice=selection[-1]['chosen']
    formal_step=100 if '100' in formal_choice else 300 if '300' in formal_choice else None
    supplementary_mean_ratio=None
    if formal_step is not None:
        extra=next(r for r in standalone['supplementary'] if r['model']==f'lora{formal_step}_seed_mean')
        supplementary_mean_ratio=float(np.mean([1-extra['improvement_pct'][k]/100 for k in METRICS]))
    primary_rule=bool(chosen_row['all_five_improved'] and dual_wins>=2)
    promote=bool(primary_rule and supplementary_mean_ratio is not None and supplementary_mean_ratio<1)
    exports=[]
    for name in names:
        df=pd.DataFrame(fusions[name][1728],columns=template.columns[1:])
        df.insert(0,template.columns[0],template.iloc[:,0])
        path=OUT/f'submissions/cell30_chronos_lora_v1_{name}.csv'
        path.parent.mkdir(parents=True,exist_ok=True)
        df.to_csv(path,index=False,float_format='%.10f')
        checked=pd.read_csv(path)
        assert checked.shape==template.shape and list(checked)==list(template)
        assert checked.iloc[:,0].equals(template.iloc[:,0])
        assert np.isfinite(checked.iloc[:,1:]).all().all() and (checked.iloc[:,1:]>=1).all().all()
        exports.append(dict(file=path.name,sha256=run.sha(path),experimental_only=not (promote and name=='causal_selected')))
    primary_labels=set(i for o in run.PRIMARY for i in range(o,o+run.H))
    extra_labels=set(i for o in run.SUPPLEMENTARY for i in range(o,o+run.H))
    overlap=dict(primary_label_rows=len(primary_labels),supplementary_label_rows=len(extra_labels),
        overlap_rows=len(primary_labels&extra_labels),combined_unique_label_rows=len(primary_labels|extra_labels),
        supplementary_additional_label_rows=len(extra_labels-primary_labels),
        independent_hidden_test=False)
    evaluation=dict(status='complete',standalone=standalone,seed_results=seed_rows,fusions=fusion_rows,
        selection=selection,integrity_checks=integrity,validation_overlap=overlap,
        primary_rule_passed=primary_rule,selected_passes_promotion_rule=promote,
        formal_choice=formal_choice,supplementary_mean_ratio_for_formal_step=supplementary_mean_ratio,
        recommendation='causal_selected' if promote else 'retain_reconstructed_R83',
        exports=exports,history_previously_exposed=True,independent_hidden_test=False,automatic_submission=False,
        evaluator_source_sha256=run.sha(__file__))
    run.write(OUT/'evaluation.json',evaluation)
    lines=['# Chronos-2 LoRA 追加训练与验证（2026-11-05）','',
        '已对每个预测起点分别训练两个随机种子；只更新 LoRA 参数，保留 100/300 步权重。所有训练标签严格早于各自预测起点。',
        '',f'训练起点数：{len(run.ORIGINS)}；独立微调运行数：{len(run.ORIGINS)*len(run.SEEDS)}；保存的步数检查点：{len(integrity)}。',
        '', '## 单模型对照：正数表示相对未微调 Chronos 改善百分比','',
        '| 验证组 | 模型 | MAE | RMSE | MAPE | MAPE>=300k | MAPE>=1M |',
        '|---|---|---:|---:|---:|---:|---:|']
    for label,rows in standalone.items():
        for r in rows[1:]:
            lines.append('| '+label+' | '+r['model']+' | '+' | '.join(f'{r["improvement_pct"][k]:+.5f}' for k in METRICS)+' |')
    lines+=['','## 加入 R83 后：正数表示相对重建 R83 改善百分比','',
        '| 方案 | MAE | RMSE | MAPE | MAPE>=300k | MAPE>=1M |','|---|---:|---:|---:|---:|---:|']
    for r in fusion_rows[1:]:
        lines.append('| '+r['model']+' | '+' | '.join(f'{r["improvement_pct"][k]:+.5f}' for k in METRICS)+' |')
    lines+=['',f'晋升条件通过：{promote}；正式起点选择：{formal_choice}；建议：{evaluation["recommendation"]}。',
        '',f'主验证覆盖 {overlap["primary_label_rows"]} 行时间标签；补充验证也覆盖 {overlap["supplementary_label_rows"]} 行，其中 {overlap["overlap_rows"]} 行与主验证重叠，新增覆盖 {overlap["supplementary_additional_label_rows"]} 行。两组分开报告，未将重叠窗口合并成独立样本。',
        '历史已被原项目多轮探索。这不是独立隐藏测试，也没有完整周六标签来证明周末泛化。未提交比赛。',
        '', '所有适配器、预测缓存、训练记录、数据前缀哈希和未来数据扰动检查均保存在本目录。基础权重沿用固定版本，未覆盖原 R83。','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    tools=OUT/'reproduction_tools'
    tools.mkdir(exist_ok=True)
    for name in ['chronos_lora_validation.py','evaluate_chronos_lora.py']:
        shutil.copyfile(run.BASE/'incoming'/name,tools/name)
    for name in ['before_lora_environment.lock.txt','after_lora_environment.lock.txt','chronos_lora_training.log','chronos_lora_smoke.log']:
        shutil.copyfile(run.BASE/'logs'/name,tools/name)
    state.update(status='complete',active_stage=None,evaluation='evaluation.json')
    run.write(OUT/'execution_state.json',state)
    archive=run.BASE/'artifacts/cell30_chronos_lora_v1_20261105.tar.gz'
    subprocess.run(['tar','--exclude=.!!!*','--exclude=*/.!!!*','-czf',str(archive),'-C',str(OUT.parent),OUT.name],check=True)
    archive.with_suffix(archive.suffix+'.sha256').write_text(run.sha(archive)+'  '+archive.name+'\n')
    print('EVALUATION_COMPLETE',json.dumps(dict(promoted=promote,formal_choice=formal_choice,archive_bytes=archive.stat().st_size)),flush=True)
    for r in fusion_rows:
        print(r['model'],r['improvement_pct'],flush=True)

if __name__=='__main__':
    main()
