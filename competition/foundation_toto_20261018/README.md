# Toto-2 1B：不同预测来源的互补实验

官方来源：[代码](https://github.com/DataDog/toto)、[论文](https://arxiv.org/abs/2605.20119)、[权重](https://huggingface.co/Datadog/Toto-2.0-1B)。固定 revision、SHA256 和实际版本在 protocol_v2.json / environment_v2.json。1,041,033,024 参数，只做零样本预测，没有比赛数据微调。

12 个输入配置 × 3 个分位数，共36专家；每个DEV完整217×289任务。raw/asinh、单变量/联合、上下文288/576/最多1152。归一化仅用当前可见历史。原 run.py 在最长前缀720处遇到32点patch整除要求；未评分前另建 run_v2.py/protocol_v2.json，从左侧截去最早不足32的点，保留原协议与原缓存，不使用未来补齐。

36次DEV前向共44.388秒，峰值约5.087GiB（不是冷启动或20次标准测速）。DEV最佳单专家 raw_joint_c576 q0.5 比最新融合平均误差高1.089646%，两项更好。它与raw_uni_c576 q0.3进入跨家族联合配方；完整复核见 ../innovation_20261018/README.md，不能用DEV分数宣称最终提升。

## 运行

先按仓库根README准备官方数据。独立Python3.12环境安装受5090支持的PyTorch；本次torch2.14.1+cu130、toto-2==2.0.0、numpy2.5.4、pandas2.3.3、scipy1.18.1，详细冻结列表在requirements.lock.txt。

```bash
python foundation_toto_20261018/download_public.py foundation_toto_20261018/checkpoint
python foundation_toto_20261018/run_v2.py dev
```

请从competition目录运行。protocol_v2已登记，不能重复register。缓存会验证协议与预测SHA；同一环境可重放，重新推理可能存在GPU浮点差异。run_v2不读取CONF，只有跨家族joint/frozen.json先固定后才运行confirm_models.py。报告复算无需下载4.16GB预训练权重，history包已有预测。
