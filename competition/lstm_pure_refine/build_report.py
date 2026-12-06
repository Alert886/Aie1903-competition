"""Read saved outcomes, report pure-model results and execute no training."""
from pathlib import Path
import numpy as np
import pandas as pd
import nbformat
from refine import ROOT,Data,metrics,read_json,write_json,sha
from evaluate_refine import DEV,CONF,KEYS

def main():
    frozen=read_json(ROOT/'runs/frozen.json');screen=read_json(ROOT/'runs/screening.json');stability=read_json(ROOT/'runs/stability.json')
    primary=stability[0];selected=frozen['selected'][0];reload=read_json(ROOT/'runs/reload.json');budget=read_json(ROOT/'runs/budget.json')
    rows=[]
    for r in stability:
        for f in r['folds']:
            rows.append({'seed':r['seed'],'origin':f['origin'],'mean_gain_percent':100*(1-f['mean_ratio']),'wins':f['wins'],**{k:100*(1-v) for k,v in f['ratios'].items()}})
    reports=ROOT/'reports';reports.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(reports/'metric_gains.csv',index=False)
    byseed=[]
    for r in stability:
        byseed.append({'seed':r['seed'],'gain_vs_old_single_percent':100*(1-r['mean_ratio']),
          'gain_vs_old_three_percent':100*(1-r['old_three_mean_ratio']),'gain_vs_previous_pure_percent':100*(1-r['previous_mean_ratio']),
          'gap_to_strong_frontier_percent':100*(r['strong_mean_ratio']-1),'metric_gain_percent':{k:100*(1-v) for k,v in r['metric_mean_ratios'].items()},
          'five_mean_metrics_improved':r['five_mean_improved'],'improved_folds':r['improved_folds'],
          'worst_metric_deterioration_percent':100*max(0,r['worst_ratio']-1)})
    # Latest hybrid is an additional reporting comparison; it never affects pure selection.
    data=Data();current_ratios=[];current_scores={};dependencies={}
    for o in DEV+CONF:
        p=ROOT.parent/f'fusion_balanced/followup_diverse/runs/{"development" if o in DEV else "confirmation"}/log_quantile40_l15_n150_joint5/{o}.npy'
        if p.exists():
            baseline=metrics(data.values[o:o+289],np.load(p));f=next(f for f in primary['folds'] if f['origin']==o)
            current_scores[o]=baseline
            current_ratios.append([f['scores'][k]/baseline[k] for k in KEYS]);dependencies[str(p.relative_to(ROOT.parent))]=sha(p)
        for seed in [42,1903,2026]:
            p=ROOT.parent/f'lstm_robust/runs/steps/log_metric25/seed{seed}/{o}/prediction0300.npy';dependencies[str(p.relative_to(ROOT.parent))]=sha(p)
    summary={'selected':selected['name'],'selected_by_development_only':True,'development_gain_percent':100*(1-selected['mean_ratio']),
       'all_history_exposed':True,'seed_results':byseed,'gpu_stage_hours':budget['charged_seconds']/3600,
       'inference_median_ms':1000*reload['median_seconds'],'inference_p95_ms':1000*reload['p95_seconds'],
       'runtime_scope':reload['scope'],'independent_blind_validation':False,'automatic_submission':False}
    if len(current_ratios)==6:
        summary['gap_to_current_quantile15_percent']=100*(float(np.mean(current_ratios))-1)
        for row,raw in zip(byseed,stability):
            row['gap_to_current_quantile15_percent']=100*(np.mean([[f['scores'][k]/current_scores[f['origin']][k] for k in KEYS] for f in raw['folds']])-1)
    write_json(ROOT/'runs/summary.json',summary);write_json(ROOT/'runs/reference_manifest.json',dependencies)
    s=byseed[0];status='满足多数区间及五项均值改善' if s['improved_folds']>=4 and s['five_mean_metrics_improved'] else '仍有指标或区间取舍，不能宣称五项均衡提升'
    text=f'''# 低容量纯 LSTM 定向优化

仅比赛原始训练CSV，从随机初始化训练LSTM。没有外部模型预测、预训练权重、教师或蒸馏；外部预测只出现在独立评分程序。

本轮登记10个配置×4个训练步数（75/150/300/600），开发区间选定 `{selected['name']}`，随后冻结两种配置并一次评估其余历史区间。{status}。旧纯模型与融合默认方案均保持不变。

固定种子42：相对旧纯LSTM单模型六折平均误差下降 **{s['gain_vs_old_single_percent']:.4f}%**，改善 **{s['improved_folds']}/6** 区间；相对旧纯三种子均值改善 **{s['gain_vs_old_three_percent']:.4f}%**；相对上一轮纯单模型改善 **{s['gain_vs_previous_pure_percent']:.4f}%**。负数表示退步。与原强融合fusion_frontier仍差 **{s['gap_to_strong_frontier_percent']:.4f}%**。完整三个种子及种子平均见 `runs/summary.json`。

五指标的六折平均改善：MAE {s['metric_gain_percent']['MAE']:.4f}%、RMSE {s['metric_gain_percent']['RMSE']:.4f}%、MAPE {s['metric_gain_percent']['MAPE']:.4f}%、M3 {s['metric_gain_percent']['M3']:.4f}%、M6 {s['metric_gain_percent']['M6']:.4f}%。最差单项退步 {s['worst_metric_deterioration_percent']:.4f}%，如超过2%旧护栏会明确保留为研究，不能掩盖。所有历史窗口反复曝光且重叠，不是独立盲测，隐藏测试未知。

## 实现与假设

采用32/64维单层共享LSTM。分段编码减少递归长度；平滑输出头只学习73个节点并插值到289步，试图减少噪声拟合。比较分位数.45/.50、增加MAE/RMSE损失权重、季节残差收缩/幅度约束、历史12/72步趋势。季节统计只取预测起点以前数据，289步同钟点索引有专门检查。

`configs.json` 是完整十项矩阵。`protocol.json` 在训练前登记；`runs/frozen.json` 记录开发选择、预测及源码哈希。不根据确认结果重选结构、步数或种子。确定性cuDNN、TF32关闭的设置同时用于训练和重载；不据此承诺跨不同硬件逐位一致。

开发实验观察：同为64维、q=.45、150步，分段输出相对旧纯模型退步约0.645%，平滑节点输出改善约0.331%。提高MAE/RMSE训练权重使开发RMSE略改善，但总体收益缩小到约0.168%。季节占比、约束残差和额外趋势未胜过上述主模型；150步后继续训练通常更差。它们支持“输出正则化和训练强度值得考虑”，并未证明可以同时解决所有负载与指标。

## 复现

保持同级 `lstm_pure_next/` 和 `lstm_scratch/`，仅复用前者原始数据Bank和后者Data/metrics工具；不加载其模型权重。依赖文件哈希也参与新权重身份校验。Python/PyTorch等版本见 `environment.json`。

```bash
# 只加载权重，不重新训练，输出路径必须尚不存在
python predict.py --device cuda --seed 42 --out my_pure.csv
python predict.py --device cpu --seed 42 --out my_pure_cpu.csv

# 小批量学习、泄漏边界、第289步、保存恢复
python refine.py verify --device cpu
python refine.py verify --device cuda

# GPU搜索，已有身份一致结果会跳过；不要改写冻结结果
python refine.py screen
python package.py verify
```

服务器目录 `/ai/aiaiai/aie1903-next-20261013/lstm_pure_refine`；Python为父目录 `.venv/bin/python`。候选CSV为 `runs/final/42/candidate.csv`，三种子均值另存 `runs/final/equal_average/candidate.csv`，均未提交比赛。

## 先看文件

- `output/jupyter-notebook/pure-refine.ipynb`：已执行、只读实验结果的Notebook。
- `reports/metric_gains.csv`：逐种子、逐区间、逐指标的误差变化。
- `runs/screening.json`：全部40个开发候选，含失败实验。
- `runs/stability.json`：三种子与等权平均的完整指标。
- `runs/reload.json`：七起点重载和前缀扰动检查，以及同步GPU测速。
- `runs/budget.json`：本轮独立GPU阶段记账 **{summary['gpu_stage_hours']:.4f}小时**，未修改其他实验账本。

纯模型217×289推理中位数 **{summary['inference_median_ms']:.3f}ms**，历史张量已驻留GPU；不含加载、特征准备，不直接和包含这些步骤的完整融合计时比较。

参考机制：[SegRNN](https://arxiv.org/abs/2308.11200)、[N-HiTS](https://arxiv.org/abs/2201.12886)、[CycleNet](https://arxiv.org/abs/2409.18479)。这是独立机制改造，不是论文复现，也不宣称发明新的LSTM算法。
'''
    (ROOT/'README.md').write_text(text,encoding='utf-8')
    nbpath=ROOT/'output/jupyter-notebook/pure-refine.ipynb';nb=nbformat.read(nbpath,as_version=4)
    nb.cells=[nbformat.v4.new_markdown_cell('# 低容量纯LSTM：损失与季节收缩\n仅原始CSV训练，10配置×4检查点，DEV选择后冻结CONF。所有窗口均已历史曝光。'),
      nbformat.v4.new_code_cell("from pathlib import Path\nimport json, pandas as pd\nROOT=Path.cwd()\nif not (ROOT/'runs/summary.json').exists(): ROOT=ROOT.parents[1]\nread=lambda p: json.loads((ROOT/p).read_text(encoding='utf-8'))\nsummary=read('runs/summary.json')\npd.DataFrame(summary['seed_results']).drop(columns=['metric_gain_percent'])"),
      nbformat.v4.new_markdown_cell('## 开发筛选\n先看五项均值是否全部改善，再看多数区间，最后平均相对误差；没有用确认区间重新挑轮数。'),
      nbformat.v4.new_code_cell("pd.DataFrame([{'name':r['name'],'gain_%':100*(1-r['mean_ratio']),'five_mean':r['five_mean_improved'],'folds_improved':r['improved_folds'],'worst_ratio':r['worst_ratio']} for r in read('runs/screening.json')])"),
      nbformat.v4.new_markdown_cell('## 逐指标、逐区间与随机种子\n正数表示改善，负数表示退步。三种子均值需同时与旧三种子均值比较，避免把随机平均收益说成架构收益。'),
      nbformat.v4.new_code_cell("pd.read_csv(ROOT/'reports/metric_gains.csv')"),
      nbformat.v4.new_markdown_cell('## 正确性与资源\n前缀扰动不能影响预测，289步必须仅取可见季节滞后；权重重载和CSV检查独立完成。'),
      nbformat.v4.new_code_cell("{'cpu':read('runs/verification_cpu.json'),'cuda':read('runs/verification_cuda.json'),'reload':read('runs/reload.json')['checks'],'gpu_hours':summary['gpu_stage_hours']}")]
    nbformat.write(nb,nbpath);print(summary)

if __name__=='__main__':main()
