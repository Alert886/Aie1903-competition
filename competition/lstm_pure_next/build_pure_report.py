"""Produce an inspectable notebook and summary from completed immutable artifacts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import nbformat
from pure_lstm import ROOT,read_json,write_json,Data,metrics,sha
from evaluate_pure import KEYS,DEV,CONF

def main():
    frozen=read_json(ROOT/'runs/frozen.json');screen=read_json(ROOT/'runs/screening.json');stability=read_json(ROOT/'runs/stability.json')
    selected=frozen['selected'][0];confirmation=read_json(ROOT/'runs/confirmation.json');reload=read_json(ROOT/'runs/reload.json');budget=read_json(ROOT/'runs/budget.json')
    winner=stability[0];rows=[]
    for result in stability:
        for fold in result['folds']:
            rows.append({'seed':result['seed'],'origin':fold['origin'],'wins':fold['wins'],
                'mean_gain_percent':100*(1-fold['mean_ratio']),**{k:100*(1-v) for k,v in fold['ratios'].items()},
                'fusion_mean_gap_percent':100*(np.mean(list(fold['ratio_to_fusion'].values()))-1)})
    out=ROOT/'reports';out.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(out/'metric_gains.csv',index=False)
    summary={'selected':selected['name'],'selection_uses_confirmation':False,'all_history_exposed':True,'baseline':'old pure LSTM log_metric25 300 steps seed42',
        'development_gain_percent':100*(1-selected['mean_ratio']),'six_fold_gain_percent':100*(1-winner['mean_ratio']),
        'six_fold_fusion_gap_percent':100*(winner['fusion_mean_ratio']-1),'all_five_each_origin':winner['all_five'],'all_four_each_origin':winner['all_four'],
        'worst_metric_deterioration_percent':100*(winner['worst_ratio']-1),'charged_gpu_stage_hours':budget['charged_seconds']/3600,
        'pure_inference_median_ms':1000*reload['median_seconds'],'note':'All stages use only raw competition data for learning. External predictions occur only in evaluation code. Same-model seed average is reported separately, never mixed with external models.'}
    summary['six_fold_old_pure_ensemble_gap_percent']=100*(np.mean([[f['scores'][k]/f['pure_ensemble_reference'][k] for k in KEYS] for f in winner['folds']])-1)
    references={};recent=[];data=Data()
    for origin in DEV+CONF:
        for seed in [42,1903,2026]:
            path=ROOT.parent/f'lstm_robust/runs/steps/log_metric25/seed{seed}/{origin}/prediction0300.npy';references[str(path.relative_to(ROOT.parent))]=sha(path)
        path=ROOT.parent/f'fusion_frontier/runs/final_models/{origin}/candidate.npy';references[str(path.relative_to(ROOT.parent))]=sha(path)
        path=ROOT.parent/f'fusion_next/runs/neural/cycle_lstm_l144_q0.4_m0.25_k73/seed42/{origin}/prediction0600.npy'
        if path.exists():
            m=metrics(data.values[origin:origin+289],np.load(path));r=next(f for f in winner['folds'] if f['origin']==origin)
            recent.append(np.mean([r['scores'][k]/m[k] for k in KEYS]));references[str(path.relative_to(ROOT.parent))]=sha(path)
    if len(recent)==6:summary['six_fold_latest_light_cycle_gain_percent']=100*(1-float(np.mean(recent)))
    write_json(ROOT/'runs/reference_manifest.json',references)
    write_json(ROOT/'runs/summary.json',summary)
    readme=f'''# 纯自建 LSTM 独立优化

本轮只用比赛原始训练 CSV，从随机权重训练共享 LSTM；没有预训练模型、外部模型预测、蒸馏或教师。独立试验12种配置、每种3个训练步数；随后根据开发集过拟合现象，单独登记前4种配置75/150/225步检查，共{len(screen)}个开发候选，最多冻结两种后才看确认区间。

选定 `{selected['name']}`。相对旧纯 LSTM 单模型（`log_metric25`，300步，种子42）：开发区间平均改善 **{summary['development_gain_percent']:.3f}%**，六区间平均改善 **{summary['six_fold_gain_percent']:.3f}%**（负数表示退步）；相对更强的原融合仍有 **{summary['six_fold_fusion_gap_percent']:.3f}%** 五项平均相对误差差距。每个区间五项都改善：**{winner['all_five']}**；每个区间至少四项改善：**{winner['all_four']}**。这是独立纯模型研究结果，不自动替换原融合。

六区间都曾被历史实验查看且有重叠，属于探索性历史回测，不能说盲测。结构及步数由开发区间固定，三种子验证不再重新挑选。完整指标包括各随机种子和等权种子平均，见 `runs/stability.json`、`reports/metric_gains.csv`。

## 文件与复现

- `pure_lstm.py`：独立模型、仅原始数据的特征/训练、预算与泄漏检查。
- `protocol.json`、`runs/frozen.json`：搜索范围、选择规则、数据与源码哈希。
- `runs/models/`：全部配置日志、预测及权重；种子42/1903/2026。
- `runs/final/42/candidate.csv`：选定纯模型候选，289行、217小区，尚未提交。
- `output/jupyter-notebook/pure-lstm.ipynb`：已执行分析 Notebook，只读结果。
- `environment.json`：运行版本；`runs/budget.json`：本轮独立GPU阶段计时。

依赖同级 `lstm_scratch/data/` 及其只读 Data/metrics 工具。评分另外依赖同级旧实验结果；预测/训练不会读取它们。服务器目录 `/ai/aiaiai/aie1903-next-20261013/lstm_pure_next`，Python为父目录 `.venv/bin/python`。

```bash
python predict_pure.py --device cuda --seed 42 --out my_pure_lstm.csv
python predict_pure.py --device cpu --seed 42 --out my_pure_lstm_cpu.csv
python pure_lstm.py verify
# 完整搜索会消耗GPU；已有完成记录且身份一致时跳过
python pure_lstm.py screen
```

原训练有cuDNN默认设置，详见 `runs/reload.json`。同设备重载通过数值容差；CPU/GPU会有正常浮点差异。纯模型推理中位数 **{summary['pure_inference_median_ms']:.3f}ms**，仅模型前向及返回217×289结果，历史张量已驻留，不含文件读取/特征准备。GPU阶段累计 **{summary['charged_gpu_stage_hours']:.4f}小时**。

## 机制与实验解释

分段 LSTM 把连续6/12个五分钟采样拼成一个输入，缩短递归链；未来时钟和只由过去数据构造的季节轮廓引导分段输出。`direct` 仅去掉季节残差的加法，依然输入历史季节统计，并非“完全无季节”消融。季节第289步会重复第1步相位，取索引始终严格小于起点。

损失使用训练前缀季节误差归一化的五指标目标加pinball，尝试log/asinh、损失权重、容量、短窗、分辨率和残差。训练步数过多可能拟合少数日内样本的噪声，所以用冻结的开发步数，不能因看到确认误差而继续调参。

参考机制：[SegRNN](https://arxiv.org/abs/2308.11200)、[CycleNet](https://arxiv.org/abs/2409.18479)。本实现是独立机制改造，不宣称复现论文性能或发明LSTM算法。
'''
    (ROOT/'README.md').write_text(readme,encoding='utf-8')
    nbpath=ROOT/'output/jupyter-notebook/pure-lstm.ipynb';nb=nbformat.read(nbpath,as_version=4)
    nb.cells=[nbformat.v4.new_markdown_cell('# 纯 LSTM：可复现优化记录\n仅比赛原始数据、随机初始化。先开发筛选，再冻结确认；历史窗口均已曝光。'),
      nbformat.v4.new_code_cell("from pathlib import Path\nimport json, pandas as pd\nROOT=Path.cwd()\nif not (ROOT/'runs/frozen.json').exists(): ROOT=ROOT.parents[1]\nread=lambda p: json.loads((ROOT/p).read_text(encoding='utf-8'))\nsummary=read('runs/summary.json')\npd.Series(summary)"),
      nbformat.v4.new_markdown_cell(f'## {len(screen)}个开发候选\n排序优先每个区间五项改善，再最差指标相对误差，最后平均误差。追加早停检查单独登记在short_steps_registration.json。没有读取确认结果来选训练步数。'),
      nbformat.v4.new_code_cell("screen=read('runs/screening.json')\npd.DataFrame([{'model':r['name'],'pure_gain_%':100*(1-r['mean_ratio']),'worst_ratio':r['worst_ratio'],'fusion_gap_%':100*(r['fusion_mean_ratio']-1),'wins':[f['wins'] for f in r['folds']]} for r in screen])"),
      nbformat.v4.new_markdown_cell('## 六区间与三个随机种子\n正数表示比旧纯LSTM误差更低。MAE/RMSE对大流量敏感，MAPE对低流量敏感，不能用平均数掩盖单项退步。'),
      nbformat.v4.new_code_cell("gains=pd.read_csv(ROOT/'reports/metric_gains.csv')\ngains"),
      nbformat.v4.new_markdown_cell('## 学习链路、前缀不变性与部署重载\n最终预测仍只能取起点以前的数据；289步特别检查同一时钟相位。'),
      nbformat.v4.new_code_cell("verification=read('runs/verification.json')\nreload=read('runs/reload.json')\n{'verification':verification,'reload_checks':reload['checks'],'inference_ms':reload['median_seconds']*1000}"),
      nbformat.v4.new_markdown_cell('## 限制\n只有六天数据，窗口重叠且多次用于研究；不能保证隐藏测试提升。本轮没有基础模型训练信号，外部模型仅是评分对照。训练更久与参数更大并不自动带来更好预测。')]
    nbformat.write(nb,nbpath)
    print(summary)

if __name__=='__main__':main()
