"""Build and execute a results notebook from completed, verified GPU trials."""
from pathlib import Path
import json
import sys
import tempfile
import nbformat as nbf
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
import numpy as np
import pandas as pd
from pilot import HERE,ROOT,METRICS,read,save,sha,load_cell217,row
from common import score_flat

OUT=HERE/'lora_gpu_verified'
reports={s:read(OUT/f'{s}.json') for s in ['tune','confirm','audit'] if (OUT/f'{s}.json').exists()}
assert reports,'No completed experiments'
verification=read(OUT/'verification.json')
assert verification['adapter_reload_test']['passed']
_,_,_,values=load_cell217(ROOT/'data')
rows=[]
for stage,r in reports.items():
    pack=np.load(OUT/f'{stage}_predictions.npz',allow_pickle=False)
    actual=values[r['origin']:r['origin']+289]
    ref=score_flat(actual,pack['base'])
    assert row('chronos_lora_mix25',actual,pack['candidate'],ref)==r['candidate']
    for metric in METRICS:
        rows.append({'stage':stage,'metric':metric,'reference':ref[metric],
                     'lora_mix25':r['candidate']['score'][metric],
                     'improvement_percent':100*(1-r['candidate']['ratios'][metric])})
table=pd.DataFrame(rows)
table.to_csv(OUT/'comparison.csv',index=False,encoding='utf-8-sig')
last=list(reports.values())[-1]
summary={'stages_completed':list(reports),'last_stage':list(reports)[-1],
         'last_stage_mean_relative_improvement_percent':100*(1-last['candidate']['relative_mean']),
         'last_stage_wins':last['candidate']['wins'],'last_stage_passes_gate':last['candidate']['passes_gate'],
         'mean_across_folds_relative_improvement_percent':100*(1-np.mean([r['candidate']['relative_mean'] for r in reports.values()])),
         'training_seconds':sum(r['training_seconds'] for r in reports.values()),
         'fit_and_prediction_seconds':sum(r['seconds'] for r in reports.values()),
         'trainable_parameters':last['training']['trainable_parameters'],
         'total_parameters':last['training']['total_parameters'],
         'peak_allocated_gib':max(r['peak_allocated_bytes'] for r in reports.values())/1024**3,
         'adopted':False,'submitted':False,'history_is_exposed':True}
all_fits=[read(p) for d in ['lora_gpu_run1','lora_gpu_run2'] for s in ['tune','confirm','audit'] if (p:=HERE/d/f'{s}.json').exists()]
summary['total_training_seconds_including_invalid_run']=sum(r['training_seconds'] for r in all_fits)
summary['canonical_evaluation_seconds']=sum(r['inference_repair']['evaluation_seconds'] for r in reports.values())
save(OUT/'summary.json',summary)
path=HERE/'output/jupyter-notebook/chronos-lora-results.ipynb'
nb=nbf.read(path,as_version=4)
m=nbf.v4.new_markdown_cell;c=nbf.v4.new_code_cell
nb.cells=[
m('''# Chronos-2 LoRA：5090 服务器实测

目标：保持原 Chronos-2 + TimesFM-3 + 时刻修正方案的五项均衡表现，测试少量参数微调是否改善预测。固定一个配置，先选型，再有条件地确认和审计。

这些历史窗口曾被多轮研究使用，结果属于探索性历史回测，不能推断官方排名。所有指标使用同一起点、相同 289 步和相同 217 个小区。'''),
c('''from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from IPython.display import display
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'lora_gpu_verified/summary.json').exists())
OUT=ROOT/'lora_gpu_verified'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
summary=read(OUT/'summary.json')
reports={s:read(OUT/f'{s}.json') for s in summary['stages_completed']}
np.random.seed(20261012)
display(summary)
comparison=pd.read_csv(OUT/'comparison.csv')
display(comparison.round(5))
print('improvement_percent：正数表示改善，负数表示退步；不是百分点，也不是官方总分。')'''),
m('''## 固定方案和采纳标准

LoRA rank 8、alpha 16、学习率 1e-5、100 步、batch=8、训练 context=576、min_past=144，种子 20261012。batch 包括目标和两个钟点协变量，不等于八个小区。训练只使用预测起点之前的标签。

每折从相同原始预训练权重开始微调，不把后续折的数据用于早期模型。更新注意力 q/k/v/o 与输出投影的 LoRA 参数；其余原模型参数保持冻结。

推理仍使用全部可用历史（上限 2048）、q0.4/q0.5 平均、原小区分组、相同钟点协变量，cross_learning=False。TimesFM 和时刻修正保持原样。

设原融合为 b，微调分支为 a，则候选为 `0.75b + 0.25a`；a 内部仍是 50% 微调 Chronos + 50% TimesFM，所以最终有效成分为 37.5% 原 Chronos、12.5% 微调 Chronos、50% TimesFM，再乘原时刻修正。这个比例事先固定，没有根据确认分数重搜。

采用门槛：五项误差比值均值 < 1，至少三项严格改善，任一项退步不超过 2%。选型起点 576，确认 864，审计 1152；前一步失败即停止。'''),
c('''display(pd.DataFrame([{'stage':s,'origin':r['origin'],'mean_relative_improvement_percent':100*(1-r['candidate']['relative_mean']),'wins':r['candidate']['wins'],'passes_gate':r['candidate']['passes_gate'],'training_steps':r['training']['steps']} for s,r in reports.items()]))
last=reports[summary['last_stage']]
print('原候选是否替换：',summary['adopted'],'；是否提交：',summary['submitted'])'''),
m('''## LoRA 的直觉与训练记录

对原权重 W 增加低秩更新：`W_new = W + (alpha/r) B A`。A、B 的中间维度 r=8；只更新 A/B，保留预训练 W。这降低训练成本，但少量数据仍然可能过拟合。

下表记录每 20 步训练损失；损失下降只说明训练目标改善，不等于五项回测指标改善。'''),
c('''for stage,report in reports.items():
    print(stage)
    display(pd.DataFrame(report['training']['logs']))
display(pd.DataFrame([{'stage':s,'training_seconds':r['training_seconds'],'fit_and_prediction_seconds':r['seconds'],'trainable_parameters':r['training']['trainable_parameters'],'total_parameters':r['training']['total_parameters'],'peak_allocated_GiB':r['peak_allocated_bytes']/1024**3,'fresh_baseline_max_abs_difference':r['fresh_baseline_max_abs_difference']} for s,r in reports.items()]))
print('表中计时为第二轮训练，不包括首轮无效运行、排队、环境准备、重新加载评分及原模型加载；预训练成本未知。')'''),
m('''## 原方案复现与保存检查

原权重按 SHA-256 核对。LoRA 前重新推理并与已冻结的同窗口缓存比较；运行中检查实际可训练参数全部为 LoRA 参数，且 100 步完整完成。未知未来目标保持 NaN，只有未来钟点协变量可见。

训练后保存适配器，重新加载并对比预测。回传本地后再次计算五项指标，防止汇总表与原始预测不一致。

首轮 `lora_gpu_run1` 的重载检查失败，已作废：`fit()` 后模型仍处于训练状态，`no_grad()` 不会关闭 Dropout。第二轮 `lora_gpu_run2` 显式 eval 并合并适配器，保持相同种子、步数、学习率和混合比例；但训练进程内预测仍与重新加载有小幅差异，其评分也不作为最终结果。

最终 `lora_gpu_verified` 直接使用第二轮保存的同一批适配器，没有再次训练或调整超参数；每折独立加载两次、合并权重、显式 float32 与 eval、关闭 autocast，要求预测逐元素一致，再重新评分。本 notebook 只引用这套通过重载验证的结果。第二处差异的具体内部原因尚未确定，不能将它直接归因为 BF16。两轮原始代码、权重、预测及失效说明保留。'''),
c('''verification=read(OUT/'verification.json')
display(verification)
assert verification['adapter_reload_test']['passed']
for r in reports.values():
    assert r['training']['steps']==100
    assert all('lora_' in n for n in r['training']['trainable_names'])
print('环境版本：')
display(last['versions'])
print('GPU：',last['gpu'])'''),
m('''## 复现与工程位置

服务器：`USER@YOUR_SERVER:YOUR_PORT`。独立工作目录：`/root/aie1903_chronos_lora_20261012`。使用原环境 `/root/aie1903_lstm_20261012/.venv/bin/python`；PEFT 0.21.2 单独放在新目录的 vendor 中，未升级原环境。

在服务器研究目录中，先导出 `PYTHONPATH=/root/aie1903_chronos_lora_20261012/vendor`，再用原解释器执行：

```bash
python evaluate_saved_lora.py --source lora_gpu_run2 --out reproduction_verified
# 从已保存的相同适配器逐折加载两次并评分；门槛失败即停止。
```

训练配置与代码保存在 lora_trial.py、plan.json；源代码、执行登记、分折 JSON、预测 NPZ、训练日志和适配器均保留。新的复现实验须使用新输出目录，避免覆盖冻结结果。训练后应从独立进程调用 evaluate_saved_lora.py，以保存适配器的部署路径为准。

[Chronos 官方微调代码](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py)；[PEFT LoRA 文档](https://huggingface.co/docs/peft/en/conceptual_guides/lora)。'''),
m('''## 结论边界

本轮只有一个预先固定的配置和一个种子。历史三折平均相对改善约 0.0246%，收益很小，尚不能证明稳定优势或班级第一。通过历史门槛也不能保证官方隐藏测试收益；失败则不调整确认日参数来追求更好数字。

如果未通过，保留原方案；这表明本次 100 步、固定 25% 分支混合没有满足均衡标准，并不证明所有 LoRA 配置都无效。后续任何学习率、步数或训练目标变化都应登记为新的探索实验。''')]
nb.metadata['kernelspec']={'display_name':'AIE1903 Python','language':'python','name':'aie1903-lora'}
nbf.validate(nb);nbf.write(nb,path)
with tempfile.TemporaryDirectory() as tmp:
    spec=Path(tmp)/'aie1903-lora';spec.mkdir()
    (spec/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'AIE1903 Python','language':'python'}),encoding='utf-8')
    manager=KernelSpecManager(kernel_dirs=[tmp])
    client=NotebookClient(nb,timeout=120,kernel_name='aie1903-lora',resources={'metadata':{'path':str(HERE)}})
    client.km=AsyncKernelManager(kernel_name='aie1903-lora',kernel_spec_manager=manager)
    client.execute(cleanup_kc=True)
nb.metadata['kernelspec']={'display_name':'Python 3 (select experiment interpreter)','language':'python','name':'python3'}
nbf.validate(nb);nbf.write(nb,path)
print(json.dumps(summary,ensure_ascii=False))
print('NOTEBOOK_EXECUTED',path)
