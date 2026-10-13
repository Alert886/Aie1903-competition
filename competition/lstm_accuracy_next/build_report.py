"""Read existing scores into a reproducible notebook and concise evidence report."""
from pathlib import Path
import numpy as np
import pandas as pd
import nbformat
from accuracy import ROOT,Data,read_json,write_json,sha
from evaluate_accuracy import DEV,CONF,KEYS

def main():
    frozen=read_json(ROOT/'runs/frozen.json');screen=read_json(ROOT/'runs/screening.json');stability=read_json(ROOT/'runs/stability.json')
    budget=read_json(ROOT/'runs/budget.json');data=Data();reports=ROOT/'reports';reports.mkdir(exist_ok=True)
    rows=[];summaries=[]
    for r in stability:
        for f in r['folds']:
            rows.append({'member':r['member'],'seed':r['seed'],'origin':f['origin'],'mean_gain_percent':100*(1-f['mean_ratio']),
                'wins':f['wins'],**{k:100*(1-v) for k,v in f['ratios'].items()}})
        summaries.append({'member':r['member'],'name':r['name'],'seed':r['seed'],
            'gain_vs_old_three_percent':100*(1-r['mean_ratio']),
            'gain_vs_old_single_percent':100*(1-r['reference_mean_ratios']['old_single']),
            'gain_vs_previous_pure_percent':100*(1-r['reference_mean_ratios']['previous_pure']),
            'gap_to_current_fusion_percent':100*(r['reference_mean_ratios']['current_fusion']-1),
            'metric_gains_percent':{k:100*(1-v) for k,v in r['metric_mean_ratios'].items()},
            'five_mean_improved':r['five_mean_improved'],'improved_folds':r['improved_folds'],
            'worst_metric_deterioration_percent':100*max(0,r['worst_ratio']-1)})
    pd.DataFrame(rows).to_csv(reports/'metric_gains.csv',index=False)
    slices=[]
    for o in DEV+CONF:
        y=data.values[o:o+289];p=np.load(ROOT/f'runs/final/ensemble/equal_average/{o}.npy')
        old=np.mean([np.load(ROOT.parent/f'lstm_robust/runs/steps/log_metric25/seed{s}/{o}/prediction0300.npy') for s in [42,1903,2026]],0)
        h=np.broadcast_to(np.arange(289)[:,None],y.shape)
        for label,mask in [('first96',h<96),('middle96',(h>=96)&(h<192)),('last97',h>=192),('low_flow',y<3e5),('middle_flow',(y>=3e5)&(y<1e6)),('high_flow',y>=1e6)]:
            target=y[mask];err=p[mask]-target;old_err=old[mask]-target
            new_scores=[np.abs(err).mean(),np.sqrt(np.square(err).mean()),np.mean(np.abs(err)/target)]
            old_scores=[np.abs(old_err).mean(),np.sqrt(np.square(old_err).mean()),np.mean(np.abs(old_err)/target)]
            slices.append({'origin':o,'slice':label,'count':int(mask.sum()),
                'mean_relative_bias_percent':float(100*np.mean(err/target)),
                'old_mean_relative_bias_percent':float(100*np.mean(old_err/target)),
                **{k:100*(1-a/b) for k,a,b in zip(['MAE_gain','RMSE_gain','MAPE_gain'],new_scores,old_scores)}})
    pd.DataFrame(slices).to_csv(reports/'slices.csv',index=False)
    slice_summary=pd.DataFrame(slices).groupby('slice').mean(numeric_only=True)
    pd.DataFrame([{'name':r['name'],'head':r['config']['head'],'peers':r['config']['peers'],'step':r['steps'],
        'gain_percent':100*(1-r['mean_ratio']),'five_mean_improved':r['five_mean_improved'],'improved_folds':r['improved_folds'],
        **{k:100*(1-v) for k,v in r['metric_mean_ratios'].items()}} for r in screen]).to_csv(reports/'development_all.csv',index=False)
    summary={'selected':[r['name'] for r in frozen['selected']],'weights':frozen['ensemble']['weights'],
        'development_gain_percent':100*(1-frozen['ensemble']['mean_ratio']),'results':summaries,
        'development_individual_checkpoints_better_mean':sum(r['mean_ratio']<1 for r in screen),
        'development_individual_checkpoints_five_means_better':sum(r['five_mean_improved'] for r in screen),
        'gpu_stage_hours':budget['charged_seconds']/3600,'data_fingerprint':data.fingerprint,
        'all_history_exposed':True,'independent_blind_validation':False,'automatic_submission':False,
        'confirmation_reselection':False,'new_benchmarking':False}
    write_json(ROOT/'runs/summary.json',summary)
    paths=[ROOT.parent/'lstm_pure_next/pure_lstm.py',ROOT.parent/'lstm_scratch/lstm_lab/core.py']
    for o in DEV+CONF:
        paths += [ROOT.parent/f'lstm_robust/runs/steps/log_metric25/seed{s}/{o}/prediction0300.npy' for s in [42,1903,2026]]
        paths += [ROOT.parent/f'lstm_pure_refine/runs/final/equal_average/{o}.npy',ROOT.parent/f'fusion_balanced/followup_diverse/runs/{"development" if o in DEV else "confirmation"}/log_quantile40_l15_n150_joint5/{o}.npy']
    write_json(ROOT/'runs/reference_manifest.json',{str(p.relative_to(ROOT.parent)).replace('\\','/'):sha(p) for p in paths})
    main=next(r for r in summaries if r['member']=='ensemble' and r['seed']=='equal_average')
    single=next(r for r in summaries if r['member']=='ensemble' and r['seed']==42)
    formula=' | '.join(f'{k} {main["metric_gains_percent"][k]:+.4f}%' for k in KEYS)
    text=f'''# 纯 LSTM：多尺度、分位数和分布预测实验

仅比赛原始 CSV，从随机权重开始训练。没有预训练模型、外部预测输入、教师或蒸馏。外部预测仅由独立评分模块读取。训练主干仍是 LSTM，增加多尺度编码、历史相关小区上下文和预测头；不宣称发明新的 LSTM 算法。

本轮登记 **24 结构 × 4 检查点 × 3 个开发起点**。从每类预测头选一个，共三种结构，开发集再固定纯模型内部混合权重 **{frozen['ensemble']['weights']}**，随后才评确认区间。三个结构分别是：{', '.join(summary['selected'])}。各自三种子均重新训练，不根据确认结果挑选。

最终固定配方、三个种子平均，相对旧纯 LSTM 三种子平均：六区间平均相对误差改善 **{main['gain_vs_old_three_percent']:+.4f}%**，改善 **{main['improved_folds']}/6** 个区间；五项均值全改善为 **{main['five_mean_improved']}**，最差单项退步 **{main['worst_metric_deterioration_percent']:.4f}%**。正数表示改善，负数表示退步。相对旧纯单模型改善 {main['gain_vs_old_single_percent']:+.4f}%；相对上一轮纯三种子改善 {main['gain_vs_previous_pure_percent']:+.4f}%；对当前 quantile15 融合仍有 **{main['gap_to_current_fusion_percent']:+.4f}%** 差距（负数代表纯模型更优）。

五指标六区间均值改善：{formula}。固定种子 42 的纯内部融合改善 {single['gain_vs_old_three_percent']:+.4f}%，三种子收益单独报告，避免把随机平均效果都归因于结构。

失败实验同样计入：96个单结构/检查点里，开发平均误差改善的有 **{summary['development_individual_checkpoints_better_mean']}** 个，五指标开发均值全改善的有 **{summary['development_individual_checkpoints_five_means_better']}** 个。完整表展示较长训练与额外机制是否过拟合；不能把内部组合的开发收益直接等同于单头结构突破。

分组解释：高流量（≥100万）MAPE改善 {slice_summary.loc['high_flow','MAPE_gain']:+.4f}%，30万–100万中流量MAPE改善为 {slice_summary.loc['middle_flow','MAPE_gain']:+.4f}%（负数是退步），这是M3仍弱的直接来源。中流量平均相对有符号偏差由旧方案 {slice_summary.loc['middle_flow','old_mean_relative_bias_percent']:+.4f}% 变为 {slice_summary.loc['middle_flow','mean_relative_bias_percent']:+.4f}%；低流量MAPE改善但RMSE改善为 {slice_summary.loc['low_flow','RMSE_gain']:+.4f}%，说明还存在局部大误差。它们是结果诊断，不是因果证明，也没有用于本轮确认后调参。

所有区间历史已反复查看且部分重叠；不是独立盲测，没有统计显著性保证，隐藏测试结果未知。既有模型与候选均保留，本轮候选没有自动提交比赛。

## 假设与实现

- 分段和多尺度：每 12 点构成 LSTM token，共享 LSTM 处理尺度 1/3/6；历史窗口加入 13/73 点平滑量。未来查询结合时间、身份和可见季节值，通过注意力读取编码状态，预测 73 个节点并插值为 289 点。
- 三类头：单一 pinball、严格有序的 q20/q40/q50/q60/q80、对数高斯位置与尺度。分布转点预测的规则是开发前固定的经验假设，不是五指标理论最优规则；特别不能把这里的 beta 视作 MAPE 最优解。
- 跨小区信息：只根据输入窗口历史相关性选择 top8 小区，读取过去形态和各自可见季节统计；不假设地理邻接、不使用未来其他小区真值。
- 四个变体：直接预测、50% 季节基准中心、历史块遮挡加小噪声、短期水平锚定。最后一个用最近 12 点与相应同钟点季节差，固定按 exp(-h/72) 衰减。它针对此前 DEV 前 96 步偏弱的证据；训练前修订登记保留在 `protocol_initial.json` 与 `amendment.json`。
- 损失为原始训练期的分布/分位数损失加五指标归一化误差。部分训练标签严格遮挡 cutoff 之后的部分，按预测跨度覆盖率平衡。窗口标准化、季节、相关矩阵和损失尺度均仅用可见数据。

## 先看文件

- `output/jupyter-notebook/pure-accuracy.ipynb`：已执行的教学与结果 Notebook。
- `runs/summary.json`：三结构 × 三种子及种子平均、固定结构融合的完整汇总。
- `reports/metric_gains.csv`：每个区间五指标变化，能直接看到退步。
- `reports/slices.csv`：前中后预测跨度与低中高流量分组，参考旧纯三种子，供解释效果而不重新挑选模型。
- `reports/development_all.csv` 和 `runs/screening.json`：全部 96 个结构/检查点结果，包括失败配置。
- `runs/frozen.json`：仅 DEV 选择的结构、固定权重、桥接候选排序、源码与预测哈希。
- `runs/confirmation.json`：冻结后的单次历史确认，不用于重新选参。
- `runs/reload.json`：63 份权重跨进程重载、前缀扰动检查。CPU/GPU 小批学习与第 289 步检查另见 `runs/verification_*.json`。
- `runs/training_prefix_checks.json`：六起点全部训练样本、标签、遮罩、权重、归一化和损失尺度的前缀不变性逐张量核验。
- `environment.json`、`delivery_manifest.json`：依赖版本和交付文件哈希。本轮独立 GPU 阶段记账 **{summary['gpu_stage_hours']:.4f} 小时**。

最终默认研究候选为 `runs/final/ensemble/equal_average/candidate.csv`，单种子另存 `runs/final/ensemble/42/candidate.csv`；各单头候选在 `runs/final/member0` 等目录。CSV 均为 289 行、217 个流量列加 timestamp，有限非负且列顺序一致。

## 运行

保持同级 `lstm_pure_next/`、`lstm_scratch/` 及原始数据目录，它们提供数据工具而不提供模型权重。PyTorch 版本详见环境记录；权重使用安全 `weights_only=True` 读取并校验数据/源码哈希。

```bash
# 权重重建最终三结构、三种子组合，不重新训练
python predict.py --device cpu --output reconstructed.csv
python predict.py --device cuda --seed 42 --output reconstructed_seed42.csv

# 先验证交付清单
python package.py verify
# 正确性会刷新验证记录与GPU账本；要保留原清单，请先复制实验目录
python accuracy.py verify --device cpu
python accuracy.py verify --device cuda

# 原始固定矩阵；身份相同的既有实验跳过
python accuracy.py screen
# 若要从零重新训练，请复制整个实验目录并清空新副本 runs，保留此冻结记录。
```

服务器 `/ai/aiaiai/aie1903-next-20261013/lstm_accuracy_next`；Python 在父目录 `.venv/bin/python`。本轮没有新增测速，以精度为研究目标。

机制来源：[MQ-RNN](https://arxiv.org/abs/1711.11053)、[DeepAR](https://arxiv.org/abs/1704.04110)、[N-HiTS](https://arxiv.org/abs/2201.12886)、[StemGNN](https://arxiv.org/abs/2103.07719)。这里只借鉴公开标准机制；没有下载权重或外部训练数据，也不是这些论文的严格复现。
'''
    (ROOT/'README.md').write_text(text,encoding='utf-8')
    nbpath=ROOT/'output/jupyter-notebook/pure-accuracy.ipynb';nb=nbformat.read(nbpath,as_version=4)
    nb.cells=[nbformat.v4.new_markdown_cell('# 纯 LSTM 精度实验\n24结构×4检查点；只用比赛原始数据。DEV筛选后冻结三头配方与固定组合，CONF只评一次，全部历史已曝光。'),
      nbformat.v4.new_code_cell("from pathlib import Path\nimport json, pandas as pd\nROOT=Path.cwd()\nif not (ROOT/'runs/summary.json').exists(): ROOT=ROOT.parents[1]\nread=lambda p: json.loads((ROOT/p).read_text(encoding='utf-8'))\nsummary=read('runs/summary.json')\npd.DataFrame(summary['results']).drop(columns=['metric_gains_percent'])"),
      nbformat.v4.new_markdown_cell('## 直觉与结构\nLSTM读取一天历史；多尺度分支同时看细节和缓慢变化。分位数头学习一组有序分位点而非仅一个平均值，例如低流量使用更保守位置、峰值使用稍高位置。分布头预测位置和尺度，但其点预测组合仅是待验证假设。历史相关小区帮助共享形态，所有相关计算只读取过去。'),
      nbformat.v4.new_code_cell("read('protocol.json')"),
      nbformat.v4.new_markdown_cell('## 完整开发矩阵与失败实验\n排名先看五指标均值是否全改善，再看多数区间，最后平均相对误差；同一规则选择每头与内部组合。确认区间从未参与排序。'),
      nbformat.v4.new_code_cell("pd.read_csv(ROOT/'reports/development_all.csv')"),
      nbformat.v4.new_code_cell("frozen=read('runs/frozen.json')\n[(r['id'],r['name'],r['recipe_weights'],100*(1-r['mean_ratio'])) for r in frozen['ranked_candidates']]"),
      nbformat.v4.new_markdown_cell('## 六区间与种子稳定性\n正数是改善，负数是退步；参考为旧纯三种子均值。不能只挑赢的区间，也不能用同一开发集反复搜索当作泛化证据。'),
      nbformat.v4.new_code_cell("pd.read_csv(ROOT/'reports/metric_gains.csv')"),
      nbformat.v4.new_markdown_cell('## 正确性\n小批量损失应下降；改变 cutoff 之后数据不能改变预测；第289步只能使用可见季节滞后。'),
      nbformat.v4.new_code_cell("{'cpu':read('runs/verification_cpu.json'),'cuda':read('runs/verification_cuda.json'),'reloaded_checkpoints':len(read('runs/reload.json')['checks']),'gpu_hours':summary['gpu_stage_hours']}")]
    nbformat.write(nb,nbpath)
    print('Summary and Notebook populated; run nbclient to validate all cells.')

if __name__=='__main__':main()
