"""Populate the skill-scaffolded notebook and execute it with this interpreter."""
from pathlib import Path
import json
import sys
import nbformat as nbf
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager
import tempfile
import pandas as pd

ROOT=Path(__file__).resolve().parent
path=ROOT/'output/jupyter-notebook/adaptation-pilot.ipynb'
nb=nbf.read(path,as_version=4)
m=nbf.v4.new_markdown_cell; c=nbf.v4.new_code_cell
nb.cells=[
m('''# 时序大模型优化：先列方向，再做冻结实验

2026-10-12。沿用 217 小区、23:00 起点、289 步预测。目标是提高班级竞赛竞争力；官方五项指标分别排名，不能把内部平均误差比值称作官方总分。

**本轮结论：三个低成本候选均未通过整个验证流程，保留原 Chronos-2 + TimesFM-3 + 时刻修正方案。LoRA 只完成前置检查和运行入口，尚未训练。**

历史回测已经被多轮研究使用，以下均为探索证据，不是新的独立盲测。'''),
c('''from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from IPython.display import display
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'pilot.py').exists() and (p/'plan.json').exists())
sys.path.insert(0, str(ROOT))
from pilot import sha, METRICS
np.random.seed(20261012)
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
tune=read(ROOT/'run1/tune.json'); confirm=read(ROOT/'run1/confirm.json')
plan=read(ROOT/'plan.json')
print('运行环境：',tune['environment'])'''),
m('''## 优化方向与依据

| 方向 | 为什么值得尝试 | 本轮范围 |
|---|---|---|
| Chronos-2 LoRA | 小步更新少量参数，验证预训练知识能否适应通信流量 | 检查官方 API、样本长度和本地环境；未训练 |
| 跨小区共享非线性适配层 | 用大模型的历史外推误差学习共享偏差，避免给每个小区单独选模型 | 实际训练 161 参数网络 |
| 小区偏差的强收缩 | 个体偏差向零收缩，减少只有几天历史造成的噪声 | CPU 实测 |
| 多时间尺度 | 检查更平稳的块内形状是否有用 | 仅 15 分钟块内形状恢复预实验；未对聚合数据运行基础模型 |

[Chronos 官方微调实现](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py)支持 LoRA。
[TimesFM 官方 LoRA 示例](https://github.com/google-research/timesfm/tree/master/timesfm-forecasting/examples/finetuning)针对 2.5，不能直接移用为 TimesFM-3 支持证据。
[多分辨率适配论文](https://arxiv.org/abs/2607.17511)提供研究动机，但领域和实现不同，本轮不是复现。
[通信流量基础模型研究](https://arxiv.org/abs/2511.17529)使用约 40 周历史，也不能据此预计本竞赛六天数据上的收益。'''),
m('''## 固定实验协议

设置在查看本轮结果前写入 `plan.json`。选型起点 576（12-02 23:00），确认起点 864（12-03 23:00）；都预测 289 步。

三种候选只在选型折比较，只有最佳且合格的一个进入确认。通过门槛：五项比值均值 < 1、至少三项严格改善、最差一项退步不超过 2%。确认失败即停止，未查看本轮审计折。

每次拟合只收到 `values[:origin]`。相邻预测重叠的一行去重；选型有 288 个历史目标时刻，确认有 576 个。所有小区高度相关，不能把 62,496 个点称为 62,496 个独立样本。

复用后来完整导出的对齐预测缓存，全程核验数据和预测 SHA-256。重新算出的原方案分数与原记录一致。'''),
c('''rows=[]
for stage,report in [('选型',tune),('确认',confirm)]:
    for row in report['rows']:
        rows.append({'阶段':stage,'方案':row['name'],'五项平均误差变化 %':100*(row['relative_mean']-1),'改善项数':row['wins'],'通过':row['passes_gate']})
comparison=pd.DataFrame(rows)
display(comparison.round(4))
comparison.to_csv(ROOT/'comparison.csv',index=False,encoding='utf-8-sig')'''),
m('''## 原方案与确认候选逐项比较

共享头在选型日五项都改善，但在确认日只改善 M3。这里的百分数是相对误差变化，不是百分点。MAE、RMSE 单位为匿名流量计数；另外三项以百分数计。'''),
c('''selected=confirm['rows'][0]
detail=pd.DataFrame([{'指标':k,'原方案':confirm['reference'][k],'适配层':selected['score'][k],'相对变化 %':100*(selected['ratios'][k]-1)} for k in METRICS])
display(detail.round(4))
detail.to_csv(ROOT/'confirmation_metrics.csv',index=False,encoding='utf-8-sig')'''),
m('''## 161 参数适配层的直觉

冻结两个基础模型，只训练一个 `8 → 16 → 1` 的共享网络。输入包括预测水平、两个模型的分歧、钟点 sin/cos、小区历史中位数/波动、预测步位置、季节轮廓与预测差异。不使用小区编号，不按小区挑模型。

拟合目标是历史外推的对数残差，扣除原方案的时刻修正。Huber 损失减轻异常值影响，并惩罚过大的输出。训练 240 步、固定种子 20261012，最终只混入 25%。

设原预测为 b，网络输出为 g，则新预测为 `b × (0.75 + 0.25 × exp(clip(g, −log(1.25), log(1.25))))`。例如网络建议增加 10%，最终仅增加 2.5%。

参数量 `(8×16+16)+(16×1+1)=161`。它是**输出适配层训练**，不是对 Chronos 或 TimesFM 权重做 LoRA。'''),
c('''display(pd.DataFrame(tune['fit']['nonlinear_shared_head']['training_log']))
print('参数量：',tune['fit']['nonlinear_shared_head']['trainable_parameters'])
print('选型训练/生成秒数：',tune['fit']['nonlinear_shared_head']['seconds'])
print('确认训练/生成秒数：',confirm['fit']['nonlinear_shared_head']['seconds'])
print('确认折块 bootstrap：',confirm['bootstrap'])'''),
m('''## 失败意味着什么

共享头只能说明某一天的校准偏差可学习，尚未证明偏差能跨日保持。确认折一小时块 bootstrap 的平均误差比值区间也在 1 以上；这个区间只描述当日时间块变化，不能当作跨日或周末泛化的置信区间。

逐小区偏差收缩五项全输，不支持继续增加个体修正自由度。块内形状恢复仅改善 MAPE，不采用；由于没有运行“聚合历史 → 基础模型 → 拆分”的完整方法，不能据此否定真正的多尺度基础模型推理。

没有根据确认结果重调学习率、融合权重或换第二个候选；原候选保持不变。'''),
m('''## LoRA 可行性与下一步

技术路线可实现，但本机只有 CPU 版 Torch，且缺少完整 Chronos-2 权重及微调依赖，因此**未产生 LoRA 性能结论**。

发现并处理两处实现风险：默认 `min_past=289` 要求至少 578 点，576 点早期折不够；计划显式设为 144，得到每小区 144 个合法切分位置。缺少 PEFT 时官方实现会回退到全量微调，本入口在运行前直接阻止该情况。

准备好的试验固定 LoRA rank=8、学习率 1e-5、100 步、batch=8、训练 context=576，保持历史钟点协变量；重算并核对零样本参考，只混入 25% 微调分支。默认仅做前置检查，实际训练需 `--run`，每折 5 分钟训练预算。运行入口只经过语法和前置检查，真实 GPU/API 联调仍待完成。

优先使用已有服务器上的原权重和兼容环境，避免重新下载、替换其他实验依赖。'''),
c('''preflight=read(ROOT/'lora_run1/preflight.json')
display(preflight)
assert not preflight['training_executed']'''),
m('''## 重现

在本目录运行，使用 `C:/Users/poror/.cache/aie1903-lstm-venv/Scripts/python.exe`：

```powershell
& $taskPython -X utf8 pilot.py tune --out reproduction
# 仅当 reproduction/frozen.json 的 chosen 非空时：
& $taskPython -X utf8 pilot.py confirm --out reproduction
& $taskPython -X utf8 verify.py
& $taskPython -X utf8 lora_trial.py
```

`$taskPython` 应先设为上面的解释器绝对路径。`verify.py`核验原交付 run1；新输出目录用于避免覆盖冻结记录。

在具备 CUDA、Chronos/PEFT 和原完整权重的服务器中，保持本工程和参考缓存的相对布局：

```bash
python lora_trial.py --model-path /absolute/path/to/chronos-2
python lora_trial.py --model-path /absolute/path/to/chronos-2 --stage tune --run
# 仅当 tune.json candidate.passes_gate 为 true 时进入 confirm；audit 同理。
```

后续阶段使用同一机器上的新生成记录；冻结记录包含绝对路径，不要直接把本机 run1 当作服务器续跑记录。没有提交排行榜或替换 CSV 的功能。'''),
c('''checks=read(ROOT/'verification.json')
assert all(checks.values())
display(checks)
for report in [tune,confirm]:
    for filename,digest in report['hashes'].items():
        assert sha(filename)==digest
print('数据、方案、代码和缓存哈希通过；旧候选未改变。')'''),
m('''## 学习与决策

1. 为什么同一天所有指标下降，仍不能立即采用？
2. 为什么只训练 161 个参数，也可能对一天的噪声过拟合？
3. 15 分钟总量相同，为什么 MAE 与 MAPE 仍会改变？

后续最有价值的是在原 GPU 环境中做一次小预算 LoRA 对照，并明确优先争取哪项官方冠军。当前没有排行榜对手成绩，也没有隐藏测试标签，不能承诺班级第一。''')]
nb.metadata['kernelspec']={'display_name':'AIE1903 experiment Python','language':'python','name':'aie1903-pilot'}
nbf.validate(nb)
nbf.write(nb,path)
with tempfile.TemporaryDirectory() as tmp:
    specs=Path(tmp)/'aie1903-pilot'; specs.mkdir()
    (specs/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'AIE1903 experiment Python','language':'python'}),encoding='utf-8')
    manager=KernelSpecManager(kernel_dirs=[tmp])
    client=NotebookClient(nb,timeout=120,kernel_name='aie1903-pilot',resources={'metadata':{'path':str(ROOT)}})
    client.kernel_manager_class = __import__('jupyter_client').AsyncKernelManager
    client.km=client.kernel_manager_class(kernel_name='aie1903-pilot',kernel_spec_manager=manager)
    client.execute()
nb.metadata['kernelspec']={'display_name':'Python 3 (select the experiment interpreter)','language':'python','name':'python3'}
nbf.validate(nb); nbf.write(nb,path)
print('EXECUTED_NOTEBOOK',path,len(nb.cells),'cells')
