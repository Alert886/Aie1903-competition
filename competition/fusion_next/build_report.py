"""Recompute the delivery tables and executable notebook from frozen artifacts."""
import csv
from support import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nbf


def main():
    data=Data();out=ROOT/'reports';out.mkdir(exist_ok=True)
    chosen=read_json(ROOT/'runs/tradeoff_selected.json')
    stability=read_json(ROOT/'runs/tradeoff_stability.json')
    origins=sorted(DEV+CONFIRM)
    pp={o:np.load(ROOT/f'runs/tradeoff/seed42/{o}.npy') for o in origins}
    scored=evaluate(pp,origins);table=[];gains=[]
    for f in scored['folds']:
        row={'origin':f['origin'],'start':str(data.timestamps[f['origin']]),
             **{k:100*(1-f['metrics'][k]/f['reference'][k]) for k in METRICS},
             'mean_gain_percent':100*(1-f['relative_mean']),'improved_metrics':f['wins']}
        table.append(row);gains.append([row[k] for k in METRICS])
    frame=pd.DataFrame(table);frame.to_csv(out/'selected_metrics.csv',index=False)
    assert all(r['improved_metrics']>=4 for r in table) and np.min(gains)>=-2
    accelerated=read_json(ROOT/'runs/accelerated_benchmark_cuda.json')
    tradeoff=read_json(ROOT/'runs/tradeoff_reload_cuda.json')
    a=next(r for r in accelerated['records'] if r['origin']==1728)
    t=next(r for r in tradeoff['records'] if r['origin']==1728)
    ledger=read_json(ROOT/'runs/budget.json');hours=sum(ledger['charged_seconds'].values())/3600
    neural_rows=read_json(ROOT/'runs/screen.json')
    best_pure=min((r for r in neural_rows if r['family']=='neural'),key=lambda r:r['pure_mean_ratio'])
    summary={'baseline':'Previously frozen fusion_frontier, not the weaker older original',
        'candidate':chosen['name'],'six_fold_gain_percent':100*(1-scored['mean_ratio']),
        'mean_metric_gains_percent':dict(zip(METRICS,np.mean(gains,axis=0).tolist())),
        'maximum_metric_deterioration_percent':float(-np.min(gains)),
        'user_four_metrics_each_origin':True,'registered_mean_positive_each_origin':scored['strict_pass'],
        'folds':table,'stability':[{'seed':r['seed'],'gain_percent':100*(1-r['mean_ratio']),
            'four_each_origin':r['user_four_metric_rule_pass'],'strict_every_origin':r['strict_pass']} for r in stability],
        'speed_unchanged':a,'speed_tradeoff':t,
        'runtime_scope':'Verified foundation forecast cache used. Full per-call fusion and feature construction timed; foundation-model inference excluded.',
        'charged_gpu_stage_hours_total':hours,'charged_gpu_stage_hours_new':hours-read_json(ROOT/'protocol.json')['previous_charged_hours'],
        'budget_note':'Stage wall-time ledger, not physical GPU utilization or pretraining cost. A few short profiling calls were outside the stage ledger.',
        'best_new_neural_alone':{'member':best_pure['name'],'development_worse_percent':100*(best_pure['pure_mean_ratio']-1)},
        'history_limitation':'Six overlapping windows repeatedly exposed during multiple exploratory rounds; not an independent blind holdout or proof of hidden-test improvement.',
        'default_replaced':False,'submitted':False}
    write_json(ROOT/'runs/delivery_summary.json',summary)
    fig,ax=plt.subplots(figsize=(8,3.8));array=np.array(gains);lim=max(abs(array.min()),abs(array.max()))
    im=ax.imshow(array,cmap='RdYlGn',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(5),METRICS);ax.set_yticks(range(6),[str(r['origin']) for r in table]);ax.set_ylabel('Forecast origin (row index)')
    for i in range(6):
        for j in range(5):ax.text(j,i,f'{array[i,j]:+.3f}%',ha='center',va='center',fontsize=9)
    ax.set_title('Guarded cycle LSTM: four gains in every historical window')
    fig.colorbar(im,ax=ax,label='Relative error reduction (%)');fig.tight_layout();fig.savefig(out/'four_metric_gains.png',dpi=180);plt.close(fig)
    simple=frame[['origin',*METRICS,'mean_gain_percent','improved_metrics']].copy()
    header='| 起点索引 | MAE | RMSE | MAPE | M3 | M6 | 五项平均 | 改善项数 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    body=''.join('| '+str(int(r.origin))+' | '+' | '.join(f'{r[k]:+.3f}%' for k in [*METRICS,'mean_gain_percent'])+' | '+str(int(r.improved_metrics))+' |\n' for _,r in simple.iterrows())
    seedtext='、'.join(f'{r["seed"]}: {100*(1-r["mean_ratio"]):.4f}%' for r in stability)
    report=f'''# 本轮优化结果（2026-10-13）

保留一个小幅收益的折中候选：**六区间每区间四项指标改善，五项相对误差平均下降 {summary['six_fold_gain_percent']:.4f}%**。MAE、RMSE、M3、M6 均改善；MAPE 最多退步 {summary['maximum_metric_deterioration_percent']:.4f}%，低于沿用的 2% 上限。对比对象是已经优化过的 `fusion_frontier`，不是更早、较弱的原方案。

最早区间（576）的五项平均误差仍上升 0.0439%。因此：满足用户“每区间至少四项改善”的条件，但不满足我们额外登记的“每区间平均误差也下降”条件。**保留候选，不替换旧默认、不自动提交。**

表中正数表示误差减少，负数表示退步；均为相对百分比，不是官方综合分或百分点。

{header}{body}

随机种子检查，六区间平均降幅为：{seedtext}。三个种子和等权平均都满足每区间四项改善。最终候选仍使用提前选定的 seed 42，没有按复验结果换种子。所有历史窗口已经多次查看且存在重叠，这种稳定性不是独立泛化证据。

## 做了哪些尝试

- 18 组低维校准；36 种历史误差树/损失/复杂度配置，每个开发区间独立训练。
- 8 种周期或全网信息聚合 LSTM/MLP 配置，3 个开发区间，100/300/600 更新步保存快照；360 个单分支组合检查。
- 30 个带四指标约束的融合配方。第一轮冻结的两个树候选平均改善 0.596% / 0.510%，但分别有 2 / 1 个区间未达到四项改善，均不合格。
- 第二轮最大化开发区间最弱四项的收益，冻结两个周期 LSTM 配方；144 点版本达到了六区间四项改善，但 MAPE 触及 2% 上限。
- 事先固定将修正幅度减半，不继续搜索权重，最终保留当前候选。该检查发生在历史结果已曝光之后，单独登记于 `runs/guard_protocol.json`。

## 为什么更复杂的 LSTM 未直接胜出

本轮最好的独立新神经分支 `{best_pure['name']}` 在开发区间仍比强融合基准差 {summary['best_new_neural_alone']['development_worse_percent']:.2f}%。只有 6 天训练数据，289 步约一天的预测跨度，以及五项指标偏好不同，是合理解释；这些不是已被单独因果实验证明的原因。单纯增加网络宽度或占满显存不能保证改善。

有效部分是误差互补和保守校准：新 LSTM 学习日周期，原融合继续提供主要预测。未来真实负载不参与分档，分档只看原模型预测。低/中/高预测负载区间的新分支权重分别为 {', '.join(f'{x:.4%}' for x in chosen['recipe']['coefficients'][:3])}，其余五个系数控制平滑负载校准。所有神经网络从随机权重训练；融合基准与历史误差树使用外部模型缓存，因此整个融合不能称为完全无外部模型。

## 速度

同一 RTX 5090，完整 217×289 融合，3 次预热、20 次 CUDA 同步计时：

| 版本 | 原流程中位数 | 新流程中位数 | 新流程 P95 | 时间减少 |
|---|---:|---:|---:|---:|
| 预测不变的加速版 | {a['previous']['median_seconds']*1000:.2f} ms | {a['accelerated']['median_seconds']*1000:.2f} ms | {a['accelerated']['p95_seconds']*1000:.2f} ms | {a['median_time_reduction_percent']:.2f}% |
| 加入周期 LSTM 的折中版 | {t['previous']['median_seconds']*1000:.2f} ms | {t['tradeoff']['median_seconds']*1000:.2f} ms | {t['tradeoff']['p95_seconds']*1000:.2f} ms | {t['median_time_reduction_percent']:.2f}% |

此处包含每次预测的历史特征构造、树、LSTM 和融合。基础 Chronos/TimesFM/LoRA 预测使用经哈希验证的缓存，**不包含基础模型推理，不能解读为完整大模型端到端速度提高相同比例**。优化是共享三种子特征、向量化季节特征、跳过旧模型未使用的特征、GPU 执行原树阈值和叶值；没有量化或改动树预测规则。首次加载时间、P95、20 次原始样本、峰值显存和源码哈希均保存在运行记录。

当前记账累计 GPU 阶段时间 {hours:.3f} 小时，其中本轮新增 {summary['charged_gpu_stage_hours_new']:.3f} 小时；这是阶段墙钟时间，不等于满负载计算时间，个别短 profiling 未计入账本，也不包括外部模型预训练成本。

## 来源与验证边界

[CycleNet](https://arxiv.org/abs/2409.18479)、[SOFTS](https://arxiv.org/abs/2404.14197) 提供了周期残差和小区间信息聚合的设计动机，本项目为独立改编，不是论文完整复现。[LightGBM 官方文档](https://lightgbm.readthedocs.io/en/stable/Parameters.html) 用于树参数与损失。其余只调研的方法与 CSDN 发现线索见 `research_sources.json`，没有把二手文章当作性能证据。

已完成小批量学习、未来扰动不影响前缀特征、第 289 步相位/季节索引、权重重新加载、旧新推理特征一致、六区间指标重算、CSV 289×218 且有限非负的检查。重载 GPU 结果存在小量浮点舍入差异，具体最大值见 `runs/tradeoff_reload_cuda.json`，未将“接近”写成逐位相同。
'''
    (out/'RESULTS.md').write_text(report,encoding='utf-8')
    path=ROOT/'output/jupyter-notebook/next-fusion.ipynb';nb=nbf.read(path,as_version=4)
    m=nbf.v4.new_markdown_cell;c=nbf.v4.new_code_cell
    nb.cells=[m('# 继续优化融合模型：四指标收益与代价\n\n目标：复核每个历史区间至少四项改善，理解 MAPE 与绝对误差的取舍。这里只读已冻结结果，不自动训练或消耗 GPU。'),
      c("from pathlib import Path\nimport sys, json\nimport numpy as np\nimport pandas as pd\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'runs/tradeoff_selected.json').exists())\nsys.path.insert(0, str(ROOT))\nfrom support import Data, METRICS, DEV, CONFIRM, current, metrics, evaluate, read_json, sha\nS = read_json(ROOT/'runs/delivery_summary.json')\nD = Data()\nprint('数据行数:', len(D.values), '小区数:', len(D.columns))\nprint('比较对象:', S['baseline'])"),
      m('## 协议与判据\n\n每个区间至少四项误差严格降低，第五项相对恶化不超过 2%，六区间五项误差比值平均低于 1。额外登记的严格条件还要求每个区间平均下降，两者分别报告。区间有重叠且多次曝光，不是独立盲测。'),
      c("origins = sorted(DEV + CONFIRM)\npredictions = {o: np.load(ROOT/f'runs/tradeoff/seed42/{o}.npy') for o in origins}\naudit = evaluate(predictions, origins)\nassert abs(100*(1-audit['mean_ratio']) - S['six_fold_gain_percent']) < 1e-10\nrows = []\nfor f in audit['folds']:\n    gains = {k: 100*(1-f['metrics'][k]/f['reference'][k]) for k in METRICS}\n    assert f['wins'] >= 4 and f['worst_ratio'] <= 1.02\n    rows.append({'起点': str(D.timestamps[f['origin']]), **gains, '平均': 100*(1-f['relative_mean'])})\ndisplay(pd.DataFrame(rows).round(4))\nprint('每区间平均也下降:', audit['strict_pass'])"),
      c("from IPython.display import Image, display\ndisplay(Image(filename=str(ROOT/'reports/four_metric_gains.png')))"),
      m('## 模型直觉与公式\n\n新模型先从历史流量减去可学习的日周期，使用 12 步 patch 的 LSTM 编码，再输出未来周期加残差。融合可写为 $p = b + w_g(\\mathrm{cliplog}(q,b)-b) + D(b)\\theta$：$b$ 是原融合，$q$ 是周期 LSTM，$g$ 按预测流量分档，$D$ 是平滑负载校准。最终把所有修正系数减半。例如原预测 100、新分支 120、权重 5%，不考虑校准时融合为 101。'),
      c("selected = read_json(ROOT/'runs/tradeoff_selected.json')\nprint('配方:', selected['recipe'])\ndisplay(pd.DataFrame(S['stability']))\nprint('最好的独立新神经分支:', S['best_new_neural_alone'])"),
      m('## 速度与失败实验\n\n计时包含完整融合和每次特征构造，基础模型预测缓存已载入；不包括基础模型推理。原先平均改善更大的树候选没有满足每区间四项改善，不应作为升级。'),
      c("rows = []\nfor key, label, member in [('speed_unchanged','预测不变','accelerated'),('speed_tradeoff','周期LSTM折中版','tradeoff')]:\n    r=S[key]\n    rows.append({'版本':label,'原中位数_ms':r['previous']['median_seconds']*1000,'新中位数_ms':r[member]['median_seconds']*1000,'新P95_ms':r[member]['p95_seconds']*1000,'减少_%':r['median_time_reduction_percent']})\ndisplay(pd.DataFrame(rows).round(3))\nfailed=read_json(ROOT/'runs/audited_summary.json')\ndisplay(pd.DataFrame([{'配方':r['name'],'平均下降_%':r['six_fold_gain_percent'],'每区间合格':r['strict_every_fold_pass']} for r in failed]))"),
      m('## 文件验证与复现\n\n新预测使用保存的权重，不重新训练。默认保留旧方案；折中候选独立命名。命令和 Linux 环境记录见目录 README。'),
      c("meta=read_json(ROOT/'runs/tradeoff_final/candidate.json')\np=ROOT/'runs/tradeoff_final'/meta['file']\nf=pd.read_csv(p)\nassert sha(p)==meta['sha256']\nassert f.shape==(289,218) and f.columns.tolist()==['timestamp',*D.columns]\nassert np.isfinite(f[D.columns]).all().all() and (f[D.columns]>=0).all().all()\nassert pd.DatetimeIndex(pd.to_datetime(f.timestamp)).as_unit('ns').equals(D.timestamps[1728:].as_unit('ns'))\nprint('CSV验证通过:', p.name)\nprint('已提交比赛:', meta['submitted'])\nprint('新增记账GPU阶段小时:', S['charged_gpu_stage_hours_new'])"),
      m('## 结论边界\n\n三种子在这些历史窗口都满足四项改善，但总体收益约 0.06%–0.07%，远小于 1%。最早区间的五项平均误差仍稍升；MAPE 持续退步，不能称为五项全面胜出。真正泛化需要未使用过的数据或官方隐藏测试。')]
    nb.metadata.kernelspec={'name':'python3','display_name':'Python 3','language':'python'}
    nbf.write(nb,path);print('REPORT_READY',summary['six_fold_gain_percent'],flush=True)


if __name__=='__main__':main()
