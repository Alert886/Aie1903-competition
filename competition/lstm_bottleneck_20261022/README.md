# 纯 LSTM：压缩历史记忆的信息瓶颈

本轮为空冻结，未升级当前纯模型。停止于 DEV，没有读取本轮 CONF、训练正式起点或产生新比赛 CSV。

直觉：只有六天历史时，模型可能记住窗口中的偶然细节。把每个 128 维历史记忆压成 32 维随机潜变量，并惩罚它偏离标准正态分布，尝试促使网络保留更容易泛化的历史信息。本轮参考 [Deep VIB（ICLR 2017）原论文](https://arxiv.org/abs/1612.00410)及[作者代码](https://github.com/alexalemi/vib_demo)，并查阅时间序列方向 [TimeSieve](https://arxiv.org/abs/2406.05036)及[作者实现](https://github.com/xll0328/TimeSieve)。这属于已发表机制的受控改编，不宣称发明新算法。没有下载其权重，也没有外部预测、数据或蒸馏。

| 配方/更新数 | 相对当前纯冠军 | 相对同结构零 KL | 相对 pure9 | 改善指标/窗口 | 最差退步 |
|---|---:|---:|---:|---|---:|
| stochastic_zero_step100 | -0.086326% | +0.000000% | +0.436205% | 1/5；1/3 | +0.720932% |
| stochastic_zero_step250 | -0.897546% | +0.000000% | -0.370116% | 0/5；0/3 | +2.347627% |
| vib_1e3_step100 | -0.114220% | -0.027616% | +0.408203% | 1/5；1/3 | +0.887509% |
| vib_1e3_step250 | -0.384845% | +0.505546% | +0.139264% | 1/5；0/3 | +1.922120% |

正数表示五项相对误差平均下降，负数表示变差。结果只覆盖 DEV `[720,864,1008]`，不能当作六折结果。主参照是上轮 IID 三种子纯组合；pure9 是更早、更弱的纯组合。仅战胜随机噪声控制不足以升级当前冠军。

100 步 VIB 相对当前纯冠军为 -0.114220%，相对同结构零 KL 为 -0.027616%；五项均值变化（正为改善）为 {"MAE": -0.09795030325212561, "RMSE": -0.11040243485613832, "MAPE": 0.052190853449041175, "M3": -0.31811898837905694, "M6": -0.09681882852585755}。
250 步 VIB 相对当前纯冠军为 -0.384845%，相对同结构零 KL 为 +0.505546%；五项均值变化（正为改善）为 {"MAE": -0.0010750282844140813, "RMSE": 0.49271502477133966, "MAPE": -1.18985058962513, "M3": -0.9299820350161525, "M6": -0.2960313813375137}。

## 本轮具体改变

仅复用已冻结的结构和源码，所有新网络参数随机初始化，没有加载外部或旧网络权重。共享 LSTM 的多尺度历史编码器保持原样，输出 36 个 128 维记忆 token。每个 token 先经过无可学习仿射的 LayerNorm，再得到 32 维 `mu` 和 `log_sigma`；训练时采样 `z=mu+sigma*epsilon`，投影回 128 维，作为原交叉注意力的键和值。没有绕过此瓶颈的原始 memory 跳接。推理使用 `mu`，因此确定性且易于重载，但这只是后验均值代入近似，不等于精确后验预测期望。

季节基线、历史水平/波动、同类小区参考、小区身份和已知未来时钟仍从原 query 通道输入。这是**历史记忆通道的条件瓶颈**，不是全模型信息瓶颈。KL 也不是直接测得的完整模型互信息。该潜变量的 sigma 与原正态预测头的 sigma 是两个不同量。

辅助项为每 token 的 `0.5*sum(mu²+sigma²−1−2*log_sigma)`，对训练窗口、小区和 token 求平均，单位 nats。主损失仍是原来的正态似然及五指标归一化损失。唯一实际配方 beta=0.001，前 25 步线性升温；控制 beta=0。两臂具有相同结构、随机初始化、样本、dropout 和标准正态 epsilon 流，都计算主梯度及 KL 梯度，然后使用 `g_main+beta_t*g_KL`、裁剪 1.0、AdamW（lr=1e-4，wd=0.01）。学到的 sigma 可以不同，因此不能声称实际扰动幅度也始终相同。

每配方 3 种子 `42/1903/2026` × 3 开发起点，共 18 次训练；固定保存 100/250 步，实际候选 2 个，控制 2 行，最多冻结 1 个。训练标签严格在该折起点之前，未见的占位标签不能进入归一化、损失或梯度；第 289 步保留主监督并只用过去季节值。按已注册公式先平均三个种子的 normal 分量，再替换固定纯组合的 normal 槽位，最后用既有波动门控。其余成员与权重不变。

候选须同时满足：相对当前纯冠军至少 4 项均值改善、整体下降、至少 2/3 开发窗口改善、最坏单折单指标退步 ≤2%，容差 1e-8；且整体和多数窗口优于同一步数的零 KL 控制。5 项均值全改善优先，随后按总体、最坏项、更新数排序。未达门槛就停，不从控制组另选新候选，也不扩展网格。

## 验证与局限

解析 KL 与 `torch.distributions` 严格一致；局部 epsilon 不消费 dropout 的随机流；beta=0 更新与主梯度更新一致；所有未使用的 KL 参数梯度置零。CPU 已验证未来替换、遮罩占位值、289 步、梯度与小批学习。训练后 36 个权重逐一 CUDA 重载及未来替换，输出严格一致；三种子与门控公式另行复算。Windows/Linux 的 NumPy 指数运算允许极小浮点差，回放在验证公式后保留官方缓存字节，这和 CUDA 固定权重严格重载是两项独立检查。

初始化导入时曾发现本目录 `bottleneck.py` 与 pandas 可选依赖同名；首次模型运行、DEV 训练或评分前改为 `memory_bottleneck.py`，保留原快照和失败说明于 `revisions/import_name_conflict/`。这次修复不改变公式。因为控制网络也新增瓶颈，其训练轨迹不应与旧 IID 网络逐位匹配；严格的归因是本轮 VIB 对本轮零 KL，而实际升级判断仍对旧冠军。

`delivery_summary.json` 记录累计训练 KL、sigma、潜变量方差及活跃维度。这些是预注册诊断，不能在看结果后用来换 beta、latent 宽度或检查点。所有历史窗口均已曝光且重叠，不是独立盲测。本轮占用 116.526 秒（0.032368 GPU 小时），包含训练和重载检查。

## 下载后先看

1. `output/jupyter-notebook/bottleneck.ipynb`：已执行的机制说明、结果和训练诊断。
2. `protocol.json`、`runs/registration.json`：固定设计和全部源码/数据/开发参考 SHA。
3. `runs/all_dev_results.json`、`runs/frozen.json`：完整 4 行结果与固定判定。
4. `runs/cpu_checks.json`、`runs/audit_cuda.json`、`runs/independent_audit.json`、`runs/composition_audit.json`：验证证据。
5. `runs/models/`、`runs/final/`：36 个权重、所有开发预测及固定组合。

保持项目目录关系，在工作副本从项目根目录执行：

```bash
python -B lstm_bottleneck_20261022/check_bottleneck.py
python -B lstm_bottleneck_20261022/checks.py
python -B lstm_bottleneck_20261022/audit.py
python -B lstm_bottleneck_20261022/audit_composition.py
python -B lstm_bottleneck_20261022/predict_frozen.py --candidate vib_1e3_step100 --origin 720 --out replay.npy
python -B lstm_bottleneck_20261022/delivery.py verify
```

审计命令会写审计文件，请保留原封存目录不变。NumPy-only 回放只验证已保存 DEV 预测，不冒充新的隐藏测试预测器。`runner.py screen` 与 `runner.py cuda_audit` 检查注册源和 GPU 授权，已有完整训练会核对并跳过；首次选择入口 `evaluate.py select` 不覆盖已有冻结。固定确认入口 `runner.py confirm_train/confirm_audit`、`evaluate.py confirm` 已实现，但必须非空冻结并绑定父级全局冻结才能调用。

依赖版本见 `runs/dependencies.json` 与 `runs/environment_cuda.json`；源与权重完整性见 `delivery_manifest.json`。未知 `.!!!` 文件和未列出扩展名在读取元数据之前排除。
