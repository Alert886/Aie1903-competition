"""Summarize frozen experiments without selecting anything from confirmation."""
import numpy as np
import pandas as pd
import nbformat
from midband import ROOT,Data,read_json,write_json,sha
from evaluate_midband import DEV,CONF,KEYS

def main():
    f=read_json(ROOT/'runs/frozen.json');screen=read_json(ROOT/'runs/screening.json');stability=read_json(ROOT/'runs/stability.json')
    paired=read_json(ROOT/'runs/matched_controls.json')['results']
    data=Data();reports=ROOT/'reports';reports.mkdir(exist_ok=True);rows=[];summaries=[]
    controls=read_json(ROOT/'runs/control_reproduction.json')
    control_frame=pd.DataFrame([{'head':r['head'],'origin':r['origin'],'step':r['step'],**r['metric_relative_changes_percent']} for r in controls])
    control_frame['mean_metric_change']=control_frame[KEYS].mean(axis=1)
    control_frame.to_csv(reports/'control_repeat.csv',index=False)
    control_summary={'comparisons':len(controls),'strict_tolerance_matches':sum(r['strict_prediction_repeat_tolerance_passed'] for r in controls),
        'max_single_metric_change_percent':float(abs(control_frame[KEYS]).max().max()),
        'max_per_fold_mean_change_percent':float(abs(control_frame.mean_metric_change).max()),
        'max_configuration_development_mean_change_percent':float(abs(control_frame.groupby(['head','step']).mean_metric_change.mean()).max())}
    for r in stability:
        summaries.append({'member':r['member'],'name':r['name'],'seed':r['seed'],
            'gain_vs_previous_nine_percent':100*(1-r['mean_ratio']),
            'gain_vs_old_three_percent':100*(1-r['reference_mean_ratios']['old_three']),
            'gain_vs_old_single_percent':100*(1-r['reference_mean_ratios']['old_single']),
            'gap_to_current_asinh_fusion_percent':100*(r['reference_mean_ratios']['current_fusion']-1),
            'metric_gains_percent':{k:100*(1-v) for k,v in r['metric_mean_ratios'].items()},
            'five_mean_improved':r['five_mean_improved'],'improved_folds':r['improved_folds'],
            'worst_metric_deterioration_percent':100*max(0,r['worst_ratio']-1)})
        for fold in r['folds']:
            rows.append({'member':r['member'],'seed':r['seed'],'origin':fold['origin'],
                'mean_gain_percent':100*(1-fold['mean_ratio']),'wins':fold['wins'],
                **{k:100*(1-v) for k,v in fold['ratios'].items()}})
    pd.DataFrame(rows).to_csv(reports/'metric_gains.csv',index=False)
    pd.DataFrame([{'name':r['name'],'head':r['config']['head'],'loss_recipe':r['config']['loss_recipe'],
        'step':r['steps'],'mean_gain_percent':100*(1-r['mean_ratio']),'five_mean_improved':r['five_mean_improved'],
        'improved_folds':r['improved_folds'],**{k:100*(1-v) for k,v in r['metric_mean_ratios'].items()}} for r in screen]).to_csv(reports/'development_all.csv',index=False)
    slices=[]
    for o in DEV+CONF:
        y=data.values[o:o+289];p=np.load(ROOT/f'runs/final/ensemble/equal_average/{o}.npy')
        old=np.load(ROOT.parent/f'lstm_accuracy_next/runs/final/ensemble/equal_average/{o}.npy');h=np.broadcast_to(np.arange(289)[:,None],y.shape)
        for label,mask in [('first96',h<96),('middle96',(h>=96)&(h<192)),('last97',h>=192),('low_flow',y<3e5),('middle_flow',(y>=3e5)&(y<1e6)),('high_flow',y>=1e6)]:
            target=y[mask];err=p[mask]-target;previous=old[mask]-target
            new=[abs(err).mean(),np.sqrt(np.square(err).mean()),np.mean(abs(err)/target)]
            before=[abs(previous).mean(),np.sqrt(np.square(previous).mean()),np.mean(abs(previous)/target)]
            slices.append({'origin':o,'slice':label,'count':int(mask.sum()),'bias_percent':float(100*np.mean(err/target)),
                'previous_bias_percent':float(100*np.mean(previous/target)),
                **{k:100*(1-a/b) for k,a,b in zip(['MAE_gain','RMSE_gain','MAPE_gain'],new,before)}})
    pd.DataFrame(slices).to_csv(reports/'slices.csv',index=False)
    summary={'selected':[r['name'] for r in f['selected']],'weights':f['ensemble']['weights'],
        'results':summaries,'data_fingerprint':data.fingerprint,
        'development_positive_checkpoints':sum(r['mean_ratio']<1 for r in screen),
        'development_five_mean_checkpoints':sum(r['five_mean_improved'] for r in screen),
        'gpu_stage_hours':read_json(ROOT/'runs/budget.json')['charged_seconds']/3600,
        'matched_control_results':paired,'control_drift':control_summary,'all_history_exposed':True,'independent_blind_validation':False,'confirmation_reselection':False,'automatic_submission':False}
    paired_csv=[]
    for r in paired:
        for fold in r['folds']:paired_csv.append({'member':r['member'],'seed':r['seed'],'origin':fold['origin'],
            'mean_gain_percent':100*(1-fold['mean_ratio']),**{k:100*(1-v) for k,v in fold['ratios'].items()}})
    pd.DataFrame(paired_csv).to_csv(reports/'matched_control_gains.csv',index=False)
    write_json(ROOT/'runs/summary.json',summary)
    references=[ROOT.parent/'lstm_accuracy_next/accuracy.py',ROOT.parent/'lstm_pure_next/pure_lstm.py',ROOT.parent/'lstm_scratch/lstm_lab/core.py']
    for o in DEV+CONF:
        references += [ROOT.parent/f'lstm_robust/runs/steps/log_metric25/seed{s}/{o}/prediction0300.npy' for s in [42,1903,2026]]
        references += [ROOT.parent/f'lstm_accuracy_next/runs/final/ensemble/equal_average/{o}.npy',ROOT.parent/f'foundation_scale_next/runs/final/asinh_c288_q35_mean/{o}.npy']
    write_json(ROOT/'runs/reference_manifest.json',{str(p.relative_to(ROOT.parent)).replace('\\','/'):sha(p) for p in references})
    main=next(r for r in summaries if r['member']=='ensemble' and r['seed']=='equal_average')
    one=next(r for r in summaries if r['member']=='ensemble' and r['seed']==42)
    paired_main=next(r for r in paired if r['member']=='ensemble' and r['seed']=='equal_average')
    conclusion='作为研究候选保留，不替换上一轮纯 LSTM：综合均值没有改善，且指标取舍明显。' if main['gain_vs_previous_nine_percent']<=0 else ('可保留为纯模型候选，但仍需按逐指标退步和隐藏测试结果判断。' if not main['five_mean_improved'] else '五项均值均改善，保留为纯模型候选；隐藏测试仍未验证。')
    gains='、'.join(f'{k} {main["metric_gains_percent"][k]:+.4f}%' for k in KEYS)
    g=pd.DataFrame(slices).groupby('slice').mean(numeric_only=True)
    text=f'''# 纯LSTM：中流量损失与稳健性

本轮只调整训练目标，保持上一轮三类 LSTM 主干与容量。全部模型从随机权重训练，仅用比赛原始 CSV；没有读取外部模型预测来训练或构造特征。

**结论：{conclusion}**

登记 **24 配方 × 4 检查点 × 3 开发起点**，每个预测头按 DEV 选一个配方，再以步长0.1搜索三个纯模型的内部权重，随后冻结才评其余三个历史起点。固定配方：{', '.join(summary['selected'])}；权重 **{summary['weights']}**。种子42/1903/2026均按同配方训练；根联合实验使用seed42，种子均值单独报告。

最终三个种子平均，相对上一轮 `lstm_accuracy_next` 九网络组合，六区间平均误差改善 **{main['gain_vs_previous_nine_percent']:+.4f}%**，改善 **{main['improved_folds']}/6** 区间，五项均值全部改善：**{'是' if main['five_mean_improved'] else '否'}**；最差单项退步 **{main['worst_metric_deterioration_percent']:.4f}%**。正数是改善，负数是退步。相对更早旧纯三种子改善 **{main['gain_vs_old_three_percent']:+.4f}%**，相对当前强融合 `asinh_c288_q35_mean` 的误差差距为 **{main['gap_to_current_asinh_fusion_percent']:+.4f}%**（负数代表纯模型更好）。固定seed42相对上一轮九网络的平均改善为 {one['gain_vs_previous_nine_percent']:+.4f}%。

五指标六区间均值变化：{gains}。

数值复现边界：{control_summary['comparisons']}个相同配方随机重训对照中，只有{control_summary['strict_tolerance_matches']}个满足原来的严格预测容差；配置级开发平均指标变化最大 {control_summary['max_configuration_development_mean_change_percent']:.4f}%，单折单指标变化最大 {control_summary['max_single_metric_change_percent']:.4f}%。cuDNN确定性设置不等于所有训练算子都确定；具体原因尚未证实。这里记录的是重新训练轨迹的变化，固定权重的重载一致性另外核验。小于这种观察到的控制漂移的收益不能单独宣称结构突破，仍需结合多种子和区间结果。

因此另行登记了冻结后匹配控制：同主干、同seed、同训练步数，但使用原始控制损失，覆盖六个历史起点与全量1728；固定混合权重也完全相同。新损失的最终三seed组合相对此匹配控制平均改善 **{100*(1-paired_main['mean_ratio']):+.4f}%**，五项均值全改善为 **{'是' if paired_main['five_mean_improved'] else '否'}**，改善 {paired_main['improved_folds']}/6 区间。配对结果只用于归因与稳定性，不重新选型；同seed仍不等于逐位确定。

开发矩阵中，96个单结构/检查点有 {summary['development_positive_checkpoints']} 个平均误差改善，{summary['development_five_mean_checkpoints']} 个五项均值全改善。全部失败结果保留，不根据确认区间再挑配方、轮数或种子。所有历史均已反复曝光且部分重叠，不是独立盲测，不能直接推断隐藏测试表现。

## 损失的直觉与边界

上一轮中流量30万–100万偏高，本轮尝试让这部分训练误差更有权重，同时限制组内平均偏差。每个窗口、小区、流量组独立按可见标签数归一化；空组跳过。真实流量组只用于训练损失与事后诊断，推理时不会看到未来真值，也不会据此选择模型。

令相对误差 r=(预测−真值)/真值。附加项为组内平均 rho(r) 加组内平均 r 的平方惩罚；尺度由该折训练期季节基线误差计算。比较绝对误差、q=.4非对称误差和平滑误差 sqrt(r²+0.1²)−0.1。非对称版本令同样大小的中流量高估承担更大损失，例如高估10%的附加未归一化代价0.12，而低估10%为0.08。平方偏差正则不是对每个误差取平方，也不保证所有指标的最优解。

8个配方：原始控制；中流量权重.25/.75/1.5；.75加.25偏差正则；.75非对称相对损失；.75平滑相对损失加.25偏差正则；.75低中高三组平衡加.25中流量偏差正则。每个配方分别用point、MQ、normal预测头。网络仍128维、同一历史LSTM与可见top8相关同伴，没有扩大容量。

结果分组诊断：中流量MAPE改善 {g.loc['middle_flow','MAPE_gain']:+.4f}%，平均相对有符号偏差由 {g.loc['middle_flow','previous_bias_percent']:+.4f}% 变为 {g.loc['middle_flow','bias_percent']:+.4f}%；高流量MAPE改善 {g.loc['high_flow','MAPE_gain']:+.4f}%，低流量RMSE改善 {g.loc['low_flow','RMSE_gain']:+.4f}%。这是对取舍的描述，不是确认后调参依据。

## 文件和复现

- `output/jupyter-notebook/pure-midband.ipynb`：已执行Notebook。
- `protocol.json`、`configs.json`、`runs/frozen.json`：登记矩阵、DEV冻结与候选排序、源码及预测哈希。
- `runs/summary.json`、`reports/metric_gains.csv`：三种子与均值的全部六区间结果。
- `reports/development_all.csv`、`runs/screening.json`：全部失败配置。
- `reports/slices.csv`：流量分组、预测跨度与偏差/M3/RMSE取舍。
- `runs/control_reproduction.json`：随机重训的原始损失控制与上一轮DEV预测比较，绝不用于训练。
- `reports/control_repeat.csv`、`runs/runtime_environment.json`：控制重训的逐折指标变化和训练运行设置，只读记录而未中途修改。
- `matched_control_protocol.json`、`runs/matched_controls.json`、`reports/matched_control_gains.csv`：冻结后匹配原始损失控制和逐折配对效果，包含所有失败结果。
- `runs/evaluator_restore_audit.json`：记录确认训练开始前，校验曾因评估脚本新增元数据字段而拒绝执行；已逐字节恢复冻结时的脚本，没有修改冻结、训练代码或选型。匹配控制登记哈希保存在该独立记录中。
- `runs/training_prefix_checks.json`、`runs/verification_*.json`、`runs/loss_checks_cpu.json`、`runs/reload.json`：全部训练张量前缀不变、遮罩外label无影响、空组安全、第289步及重载检查。
- `environment.json`、`delivery_manifest.json`：环境与白名单交付哈希。未知 `.!!!` 文件保留原处并排除交付；本轮GPU阶段记账 {summary['gpu_stage_hours']:.4f}小时。

候选CSV：`runs/final/ensemble/equal_average/candidate.csv`；seed42为 `runs/final/ensemble/42/candidate.csv`。没有自动提交比赛。旧模型、冻结文件和候选未修改。

保持同级 `lstm_accuracy_next`、`lstm_pure_next`、`lstm_scratch` 与原始数据目录；只复用定义，不读取它们的权重来训练。模型源码/数据哈希参与安全加载校验。

```bash
python package.py verify
python predict.py --device cpu --output reconstructed.csv
python predict.py --device cuda --seed 42 --output reconstructed_seed42.csv
# 正确性会刷新日志；保留清单时先复制整个实验目录
python midband.py verify --device cpu
python check_training_prefix.py
# 随机重新训练固定矩阵；身份匹配的既有实验跳过
python midband.py screen
```

服务器目录 `/ai/aiaiai/aie1903-next-20261013/lstm_midband_next`，Python为父目录 `.venv/bin/python`。研究机制沿用上一轮记录中的 MQ-RNN / DeepAR / N-HiTS / StemGNN，仅使用标准结构和原始训练数据，不是论文或预训练权重复用。
'''
    (ROOT/'README.md').write_text(text,encoding='utf-8')
    nbpath=ROOT/'output/jupyter-notebook/pure-midband.ipynb';nb=nbformat.read(nbpath,as_version=4)
    nb.cells=[nbformat.v4.new_markdown_cell('# 中流量损失与稳健性\n24配方×4检查点，仅原始数据随机训练。DEV选型后冻结，CONF不重选；全部历史已曝光。'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json,pandas as pd\nROOT=Path.cwd()\nif not (ROOT/'runs/summary.json').exists():ROOT=ROOT.parents[1]\nread=lambda p:json.loads((ROOT/p).read_text(encoding='utf-8'))\ns=read('runs/summary.json')\npd.DataFrame(s['results']).drop(columns=['metric_gains_percent'])"),
        nbformat.v4.new_markdown_cell('## 训练目标\n相对误差r=(预测−真值)/真值。每窗口、小区、真实流量组独立计算平均绝对/平滑/非对称误差与平均r的平方偏差惩罚，再按训练期季节尺度归一化。真实分组只用于训练损失，推理不读取未来标签。'),
        nbformat.v4.new_code_cell("read('protocol.json')['loss_recipes']"),
        nbformat.v4.new_markdown_cell('## 全开发矩阵与失败结果\n相对上一轮九网络：先五项均值全改善，再同时均值下降且多数折改善，再按总体均值排序。'),
        nbformat.v4.new_code_cell("pd.read_csv(ROOT/'reports/development_all.csv')"),
        nbformat.v4.new_markdown_cell('## 六区间、三种子与流量偏差\n正数是改善，负数是退步；同一指标在不同流量组可能方向相反。'),
        nbformat.v4.new_code_cell("pd.read_csv(ROOT/'reports/metric_gains.csv')"),
        nbformat.v4.new_code_cell("pd.read_csv(ROOT/'reports/slices.csv').groupby('slice').mean(numeric_only=True)"),
        nbformat.v4.new_markdown_cell('## 同结构、种子、步数的原损失匹配控制\n此诊断单独登记，只帮助判断新损失的效果，不改变冻结方案。训练轨迹仍可能有数值漂移。'),
        nbformat.v4.new_code_cell("pd.DataFrame([{'member':r['member'],'seed':r['seed'],'mean_gain_percent':100*(1-r['mean_ratio']),'five_mean_improved':r['five_mean_improved'],'improved_folds':r['improved_folds']} for r in s['matched_control_results']])"),
        nbformat.v4.new_markdown_cell('## 正确性和控制复现'),
        nbformat.v4.new_code_cell("{'loss_checks':read('runs/loss_checks_cpu.json'),'training_prefix':read('runs/training_prefix_checks.json'),'reloads':len(read('runs/reload.json')['checks']),'control_checks':len(read('runs/control_reproduction.json')),'gpu_hours':s['gpu_stage_hours']}")]
    nbformat.write(nb,nbpath);print('Report populated; execute the notebook separately.')

if __name__=='__main__':main()
