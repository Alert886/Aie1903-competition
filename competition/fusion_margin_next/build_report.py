"""Post-freeze reporting and independent arithmetic audit; never fits parameters."""
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
import margin_run as m

def independent_metrics(y,p):
    err=np.abs(np.asarray(y,dtype=np.float64)-p)
    return [float(err.mean()),float(np.sqrt(np.square(err).mean())),float((err/y).mean()*100),
            float((err[y>=300000]/y[y>=300000]).mean()*100),float((err[y>=1000000]/y[y>=1000000]).mean()*100)]

def main():
    m.assert_source();f=m.read(m.ROOT/'runs/frozen.json');c=m.read(m.ROOT/'runs/confirmation.json');data=m.Data()
    assert c['frozen_sha256']==m.sha(m.ROOT/'runs/frozen.json')
    rows=m.read(m.ROOT/'runs/screen_with_controls.json')
    report=[];audit=[]
    for recipe,confirmed in zip(f['selected'],c['results']):
        assert recipe['name']==confirmed['name'];name=recipe['name']
        control_name=recipe['matched_calibration']['name']
        control=next(r for r in rows if r['name']==control_name)
        cp={o:m.predict(control,o) for o in m.ALL};controlreport=m.report(cp,m.ALL)
        control_dir=m.ROOT/'runs/matched_controls'/control_name;control_dir.mkdir(parents=True,exist_ok=True)
        for o,pred in cp.items():np.save(control_dir/f'{o}.npy',pred)
        m.write(control_dir/'result.json',{'all_six':controlreport,'development_recipe_sha256':m.sha(m.ROOT/f'runs/development/{control_name}/result.json')})
        arrays={o:np.load(m.ROOT/f'runs/final/{name}/{o}.npy') for o in m.ALL}
        ref_ratios=[]
        for o in m.ALL:
            y=data.values[o:o+289];score=np.array(independent_metrics(y,arrays[o]));base=np.array(independent_metrics(y,m.arrays(o)['current']))
            actual=next(r for r in confirmed['all_six']['folds'] if r['origin']==o)
            error=float(np.max(np.abs(score-np.array([actual['metrics'][k] for k in m.METRICS]))))
            assert error<1e-8;ref_ratios.append(score/base)
            weights=np.array(recipe['coefficients']);base,d,_,mix,ng=m.design(o,recipe['family'],recipe['gate'])
            assert (weights[:mix]>=0).all() and np.max(weights[:mix].reshape(-1,ng).sum(0))<=.45+1e-8
            assert np.max(np.abs(weights[mix:]))<=.025+1e-8
            gates=m.gates(base,recipe['gate']);assert np.max(np.abs(gates.sum(-1)-1))<1e-12
            audit.append({'name':name,'origin':o,'independent_metric_max_abs_error':error,'gates_partition_unity':True,'bounds_verified':True})
        r=np.array(ref_ratios);mean=(1-r.mean(0))*100
        assert np.max(np.abs(mean-np.array(list(confirmed['all_six']['metric_gain_percent'].values()))))<1e-9
        csvpath=m.ROOT/f'runs/final/{name}/candidate.csv';frame=pd.read_csv(csvpath)
        assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*data.columns]
        assert np.isfinite(frame[data.columns].to_numpy()).all() and (frame[data.columns].to_numpy()>=0).all()
        report.append({'name':name,'all_six':confirmed['all_six'],'development':confirmed['development'],'confirmation':confirmed['confirmation'],
                       'matched_control_all_six':controlreport,'increment_vs_matched_control_percentage_points':confirmed['all_six']['mean_gain_percent']-controlreport['mean_gain_percent'],
                       'sensitivity':confirmed['sensitivity'],'csv_sha256':m.sha(csvpath)})
    rebuilt=m.ROOT/'runs/cli_rebuild.csv'
    cli_check=None
    if rebuilt.exists():
        expected=m.ROOT/f'runs/final/{f["selected"][0]["name"]}/candidate.csv'
        assert m.sha(rebuilt)==m.sha(expected)
        cli_check={'command':'predict_margin.py --candidate 0 --origin 1728 --seed mean','csv_sha256':m.sha(rebuilt),'bitwise_match':True}
    m.write(m.ROOT/'runs/independent_audit.json',{'checks':audit,'cli_check':cli_check,'data_sha256':data.fingerprint,'audit_source_sha256':m.sha(__file__),'time_epoch':time.time()})
    m.write(m.ROOT/'runs/delivery_summary.json',{'current_reference':m.BASE,'results':report,'freeze_sha256':m.sha(m.ROOT/'runs/frozen.json'),'historical_exploratory':True})
    lines=['# 新基准的负载与跨度融合实验','','本轮唯一主参考为 `foundation_scale_next/runs/final/asinh_c288_q35_mean`。正数表示误差下降；先逐折算相对误差，再平均。不是官方综合分。所有窗口多次曝光且存在重叠，以下为探索性历史回测，不是独立盲测。','','## 冻结结果','','|候选|DEV平均|CONF平均|六折平均|五项均值改善数|区间均值改善数|最大单项退步|','|---|---:|---:|---:|---:|---:|---:|']
    for r in report:
        a=r['all_six'];lines.append(f'|{r["name"]}|{r["development"]["mean_gain_percent"]:+.6f}%|{r["confirmation"]["mean_gain_percent"]:+.6f}%|{a["mean_gain_percent"]:+.6f}%|{a["mean_metric_wins"]}/5|{a["improved_folds"]}/6|{a["worst_single_deterioration_percent"]:.6f}%|')
    for r in report:
        lines += ['',f'### {r["name"]}','','|指标|六折平均改善|','|---|---:|']
        for k,v in r['all_six']['metric_gain_percent'].items():lines.append(f'|{k}|{v:+.9f}%|')
        lines += ['','|起点|平均改善|改善指标数|','|---|---:|---:|']
        for row in r['all_six']['folds']:lines.append(f'|{row["origin"]}|{row["gain_percent"]:+.6f}%|{row["improved_metrics"]}/5|')
        lines += ['',f'相同门控、目标和正则的纯校准对照六折平均改善 {r["matched_control_all_six"]["mean_gain_percent"]:+.6f}%；成员组合额外改善 {r["increment_vs_matched_control_percentage_points"]:+.6f} 个百分点。','','|固定种子替换|平均改善|五项均值改善数|区间改善数|','|---|---:|---:|---:|']
        for seed,sr in r['sensitivity'].items():
            s=sr['all_six'];lines.append(f'|{seed}|{s["mean_gain_percent"]:+.6f}%|{s["mean_metric_wins"]}/5|{s["improved_folds"]}/6|')
        lines += ['',f'CSV SHA256：`{r["csv_sha256"]}`。']
    lines += ['','## 方法与运行','','36 个预登记配方：成员组 3 × 门控 3 × 目标 2 × 正则 2。纯校准对照、纯网络三个架构分别均值、多样性七专家；门控为平滑负载5档、已知前中后3段、平滑负载3档×步段3段。每门控所有专家权重和≤0.45，每个校准系数±2.5%；专家先裁剪到参考预测的1/1.5至1.5倍。预测特征只含当前参考预测、固定成员预测、已知步长。','','`minimum_gain` 最大化五项 DEV 平均收益的最小值；`mean` 优化五项平均。均限制每项 DEV 均值不退和单折单项≤2%。先按合理数值余量筛五项，再选四项，且要求整体均值改善、至少2/3开发区间改善。按最高均值与最高最小收益各冻结1个；只复验一次，不按确认结果调权。','','在本目录运行：','','```powershell','python margin_run.py audit','python predict_margin.py --candidate 0 --origin 1728 --seed mean --output rerun_candidate.csv','```','','重做搜索需复制目录并保留原冻结记录，按 `register` → `search` → `freeze` → `confirm` 顺序。现有目录禁止覆盖注册、冻结或确认。`predict_margin.py` 从原项目的固定预测缓存重建本层融合，自动核对文件哈希；不重新调用基础神经网络。缓存需要与本目录一起按原项目相对结构共享。','','主结果先对各随机分支的三个种子预测平均，再裁剪/融合。敏感性只替换成员种子，始终保持 asinh 参考完全不变；`equal_average` 是三套固定种子融合结果再平均，因此与主结果可有裁剪次序差异。没有择种子。','','## 文件与验证','','- `protocol.json`：预登记方案、固定参考和依赖源码哈希。','- `inputs_development.json` / `inputs_confirmation.json`：阶段隔离的源文件哈希。','- `runs/screen_with_controls.json`：全部36结果及匹配校准对照，失败结果也保留。','- `runs/frozen.json` / `runs/handoff_development.json`：冻结系数、DEV预测哈希。','- `runs/confirmation.json` / `runs/delivery_summary.json`：一次复验、种子敏感性和完整五指标。','- `runs/final/<候选>/candidate.csv`：289行×217预测列及timestamp。','- `runs/audit.json` / `runs/independent_audit.json`：缓存重建、前缀不变、独立五指标、系数界限与CSV检查。','','组合层重加载逐点一致，未来真值修改不改变组合结果；第289步仅用已知预测步长。基础模型权重/训练的前缀验证沿用原包记录，本轮没有重训或声称重新完成所有基础网络权重审计。未知 `.!!!*` 文件保留且排除所有清单，未读取内容。']
    (m.ROOT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    summary=[]
    for r in rows:
        d=r['development'];summary.append({'name':r['name'],'optimizer_success':r['optimizer_success'],'feasible':r['min_constraint']>=-2e-7,
            'mean_gain_percent':d['mean_gain_percent'],'minimum_metric_mean_gain_percent':d['minimum_metric_mean_gain_percent'],
            'wins_with_margin':d['mean_metric_wins_margin'],'improved_folds':d['improved_folds'],
            'reason':'selected' if r['name'] in [s['name'] for s in f['selected']] else 'lower registered development rank or inadequate strict five-metric margin'})
    m.write(m.ROOT/'runs/all_trials.json',summary)
    files={str(p.relative_to(m.ROOT)).replace('\\','/'):m.sha(p) for p in m.ROOT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json' and '__pycache__' not in p.parts and not any(part.startswith('.!!!') for part in p.parts)}
    m.write(m.ROOT/'delivery_manifest.json',{'files':files,'excluded_name_prefix':'.!!!','generated_epoch':time.time()})
    print('Readme, audit, fixed matched controls, manifest and delivery summary saved; no refit.')

if __name__=='__main__':main()
