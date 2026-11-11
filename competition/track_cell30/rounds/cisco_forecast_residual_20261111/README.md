# Trial13：Cisco CTSM 1.0，未通过

补测公开、Apache-2.0 的 Cisco CTSM **1.0 250M 从零训练版**，区别于旧七家族，也区别于 500M continued-pretraining preview。此前核对的 GitHub 记录未找到 Cisco/CTSM 执行。监控序列预训练只提供尝试依据，不能把官方基准成绩当成本题收益。

实际模型已在两个工作日历史窗口运行成功，但五个非空方向没有共同改善的非负组合。**权重全零，FIT 五项收益均为 0%**，未通过逐项 0.1% 门槛；1439、legacy、受保护周日未进入本轮评分。三位独立审查员通过协议、拒绝性能。有效提升仍为 0，无正式 CSV 或官网提交。

## 固定输入与推理

- 可见前缀为 571/860×30；每 Cell 独立输入，保留原列顺序。
- 官方粗细分辨率比为 60。粗序列是右对齐完整 60 点块的**均值**，5 分钟数据对应 5 小时均值，单位保持流量：分别为 `[31:571]` 的 9 点、`[20:860]` 的 14 点。fine 为末 512 点；未改变聚合因子。
- 原生每块输出 128 步，官方递推三块后截为 289 步。fine/coarse 只追加自身预测均值，不接触未来真值；超过 128 步的分位数属于条件 rollout，不能声称已校准的联合边缘分布。
- 保存原始 15Q、排序裁零 support、原生 mean、粗细输入及五个头。q50 是 **索引 7**。MAE 用 q50，RMSE 用原生 mean（非负投影），三个百分比头为 midpoint-mass/逆流量离散加权中位数；空掩码回退 q50。这是近似决策，未作连续分布最优保证。
- 两窗负分位投影计数 1435/984、重排 50/7；≥100万头空支持回退 401/253。原始输出透明保留。骨干 forward 有限值 hook 在上游 `nan_to_num` 之前执行；实际原始输出均有限，未发生其掩盖非有限输出的迹象。

## 复现

1. 分析环境 `python prepare.py` 打包当前工作日前缀。
2. Linux `python bootstrap.py` 创建独立 Python 3.11 环境；本次用 `--torch-wheel` 同版本官方 PyPI 文件修复慢下载，见 `ENVIRONMENT_NOTES.md`。下载 `checkpoint.json` 固定的 `torch_model.pt`，保留其 SHA；权重与 wheel 不进 Git。
3. `env311/bin/python run_cisco.py`：一次固定配置、30 Cell、两个 FIT 窗口，没有微调或参数搜索。实际 Python 3.11.18、Torch 2.14.1+cu130、Cisco 1.0.2、TimesFM 1.3.0、FP32。实际依赖版本在 `trained/environment.json`。
4. `python study.py select` 冻结，再 `python study.py evaluate`；FIT 失败提前拒绝，直接评估入口也先执行门槛。

实际使用的七份上游源码快照在 `runtime_source/`，与 `trained/source_identity.json` 一一对应。模型、输入、源码、计划和输出身份均闭合，独立评分、梯度及凸性检查支持零解；不需要重复 GPU 或扫配置。

当前粗历史短、预测超过原生单块、15Q 百分比近似均限制迁移。新模块不读取周日，不意味着继承旧底座从未用周日。weekday proxy 不是 Second Guarded 的精确逐窗重放；同一官网文件五项各改善 5% 的目标不变。

来源：[固定模型卡](https://huggingface.co/cisco-ai/cisco-time-series-model-1.0/blob/038831104abace772bd50bffe76da0c77c364c51/README.md)、[官方代码](https://github.com/splunk/cisco-time-series-model/tree/faa2adc0ce970239cb0f7b76f4bf97282575d36c)、[运行包](https://pypi.org/project/cisco-tsm/1.0.2/)。
