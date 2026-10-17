"""Write factual DEV-only handoff and file integrity inventory."""
from moirai_run import ROOT,PROJECT,read,write,sha
import numpy as np
f=read(ROOT/'runs/frozen.json');a=read(ROOT/'runs/independent_audit.json')
experts=read(ROOT/'runs/experts_development.json');rows=read(ROOT/'runs/screen.json')
best=max(experts,key=lambda r:r['mean_gain_percent'])
native=a['native_calls'];cpu=np.load(ROOT/'smoke_cpu.npy',allow_pickle=False);gpu=np.load(ROOT/'smoke_cuda.npy',allow_pickle=False)
diff=abs(cpu-gpu)
numerics=dict(max_absolute=float(diff.max()),mean_absolute=float(diff.mean()),
    normalized_RMSE=float(np.sqrt(np.mean(diff**2))/np.sqrt(np.mean(cpu**2))),
    max_relative_where_cpu_above1000=float((diff[cpu>=1000]/cpu[cpu>=1000]).max()),
    explanation='FP32 CPU/GPU kernels differ slightly. Relative error near clipped zero is not a useful bound; own-device checkpoint reload and future mutation are exact. No bitwise CPU/GPU claim.')
summary=dict(current='accuracy_seed_next/runs/objective_blend/equal_average',current_retained=True,
    registered_experts=18,prediction_files=54,native_inference_calls=18,meta_fits=38,
    selected=f['selected'],best_single_expert=best['name'],best_single_mean_gain_percent=best['mean_gain_percent'],
    maximum_moirai_weight=max(abs(r['coefficients'][0]) for r in rows if r['expert'] is not None),
    best_meta_mean_gain_percent=max(r['mean_gain_percent'] for r in rows),best_meta_metric_wins=max(r['metric_wins'] for r in rows),
    inference_seconds=sum(r['seconds'] for r in native),peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in native),
    hardware='one RTX5090, serial inference,FP32',pretraining_cost='unknown',
    CPU_GPU_numerics=numerics,expert_manifest_sha256=sha(ROOT/'runs/experts_development.json'),
    frozen_sha256=sha(ROOT/'runs/frozen.json'),audit_sha256=sha(ROOT/'runs/independent_audit.json'),
    historical_repeatedly_exposed=True,blind_validation=False,CONF_read=False,
    conclusion='No eligible standalone integration. Every registered expert retained for a separately registered parent joint-family experiment. No CONF/final CSV generated for an empty frozen set.')
write(ROOT/'delivery_summary.json',summary)
text=f'''# Moirai-2.0：固定版本的开发折实验

本轮没有产生可保留的单家族升级，当前方案仍是 `accuracy_seed_next/runs/objective_blend/equal_average`。18 个专家在固定有界融合中均取零权重（最大浮点权重 {summary['maximum_moirai_weight']:.3g}）。最好的独立专家 `{best['name']}` 的五指标平均相对误差比当前高 {-best['mean_gain_percent']:.4f}%。仅全局校准带来 {summary['best_meta_mean_gain_percent']:.6f}% 平均收益，但只改善两项，未满足用户至少四项要求，因此 `runs/frozen.json` 的候选列表为空。

这是反复曝光的历史开发折研究，不是盲测；没有读取本轮确认折预测/评分，没有生成失败候选的正式 CSV。全部专家仍交给主流程做另行登记的跨模型联合实验；单家族零权重不能直接证明跨家族组合无用。

先看 `delivery_summary.json`、`runs/experts_development.json`（每个单专家五指标及54个预测哈希）、`runs/screen.json`（含失败的全部38拟合）和 `runs/independent_audit.json`。全部开发折预测为 `runs/experts/{{raw|asinh}}_c{{288|576|full}}_q{{30|40|50}}/{{720|864|1008}}.npy`。`runs/native` 另保留官方输出的九个分位数；本轮只允许使用预登记的0.3/0.4/0.5，不根据额外分位数追加选择。

模型来自 [Salesforce 官方 uni2ts](https://github.com/SalesforceAIResearch/uni2ts) 和 [Moirai-2.0-R-small 权重](https://huggingface.co/Salesforce/moirai-2.0-R-small)。`source_lock.json` 锁定 Git/HuggingFace commit、源码压缩包与两个权重文件 SHA256；权重共11,387,208参数、45,557,824字节。官方模型源码未修改，也未微调。官方代码直接预测64步，再按原生递归分位数算法扩展到289步。

217个小区作为独立单变量序列批量推理。输入只使用起点前数据。raw保留原量纲；asinh的每小区尺度是**完整可见前缀**的算术均值，即使模型只读取最近288/576点；变换后取指定上下文，输出sinh逆变换再裁非负。原生分位数不排序、不插值。第一个输出对应起点，第289个对应起点+288，包含非整点起点的索引检查。

矩阵固定为 raw/asinh × context288/576/full × q0.3/0.4/0.5，共18专家。每个专家分别做mean和weakest两目标，加两个匹配校准对照，共38拟合。预测是 current×(1+cal)+weight×(expert-current)，weight∈[0,1]，cal∈[-0.01,0.01]，且底座系数非负。每折单指标退步上限2%；实际保留优先五项均值改善、其次四项，整体平均下降且多数区间平均改善。用户放宽为四项的修订发生在任何DEV专家推理/评分之前，原协议及源码保存在 `revisions/`；没有增加矩阵。

5090沿用已验证的torch2.11.0+cu128；官方包依赖声明torch<2.5，因此采用独立`.venv-moirai`、固定源码`--no-deps`和最少固定推理依赖。这是经过CPU/GPU smoke验证的兼容配置，并非声称满足官方全部版本约束。完整实际版本在两个smoke JSON中。训练数据不进入预训练权重更新。

CPU和GPU各自都通过了未来数据改动不影响预测、权重重载预测完全一致检查。CPU/GPU数值不宣称逐位相同：两序列smoke最大绝对差 {numerics['max_absolute']:.6g}，归一化RMSE {numerics['normalized_RMSE']:.6g}；极小且裁零的输出会放大逐点相对误差。独立审计精确重构54个注册专家切片及38个融合预测，复算全部五指标并检查梯度和289点映射。

18次完整217小区原生预测总耗时 {summary['inference_seconds']:.3f} 秒，峰值分配显存 {summary['peak_allocated_bytes']/1024**2:.2f} MiB。这是本轮FP32推理记录，不是20次标准测速，也不包含模型历史预训练成本；后者未知。

## 复现

在工程根目录运行（服务器Linux例子；本地DEV融合可用现有Python）：

```bash
python foundation_moirai_20261018/prepare_sources.py
.venv/bin/python foundation_moirai_20261018/bootstrap_env.py
.venv-moirai/bin/python foundation_moirai_20261018/moirai_run.py smoke --device cpu
.venv-moirai/bin/python foundation_moirai_20261018/moirai_run.py smoke --device cuda
.venv-moirai/bin/python foundation_moirai_20261018/moirai_run.py infer --device cuda
python foundation_moirai_20261018/audit_dev.py
```

使用随仓库保留的协议、`source_lock.json`和结果重载。`moirai_meta.py search`/`freeze`是初次DEV拟合入口，禁止对现有冻结文件覆盖运行；若要完全重新拟合，应在独立工程副本中归档该轮`runs/frozen.json`及旧DEV结果，并保留协议/修订历史。本轮`register`是初始历史协议创建入口，随后四指标修订已永久记录；复验使用提交的最终协议。

`remote_session.py`只在进程内接收密码，没有保存任何凭据。源码/日志/JSON/专家npy适合共享；大权重、完整vendor、打包传输缓存和native输出可按仓库体积策略保留在本地，`prepare_sources.py`可按哈希恢复官方权重。任何未知`.!!!*`文件与Python缓存均排除在交付清单外。
'''
(ROOT/'README.md').write_text(text,encoding='utf-8')
files={}
for path in sorted(ROOT.rglob('*')):
    if not path.is_file() or path.name=='manifest.json' or any(part.startswith('.!!!') or part=='__pycache__' for part in path.relative_to(ROOT).parts):continue
    files[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
write(ROOT/'manifest.json',dict(files=files,total_bytes=sum(v['bytes'] for v in files.values()),
    no_credentials=True,excluded=['.!!!*','__pycache__','manifest.json itself'],CONF_read=False))
print('DELIVERED',len(files),'files',summary['inference_seconds'],'inference_seconds')
