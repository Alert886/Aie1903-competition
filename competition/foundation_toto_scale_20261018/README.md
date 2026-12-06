# Toto 2.5B 固定输入规模对照：DEV 未通过

固定的 18 次拟合没有合格候选。组件替换六组全部选择 alpha=0；独立加入仅一个配方有约 0.007591% 的平均误差收益，但只有三项平均指标改善，达不到至少四项要求。冻结集合为空，未执行 CONF、最终 1728 或额外 20 次测速。已发布默认方案保持不变。

这次只改变 Toto 同系列模型规模：从 1B 换成官方 [Datadog/Toto-2.0-2.5B](https://huggingface.co/Datadog/Toto-2.0-2.5B)。raw_joint_c576、217 小区联合预测、FP32、seed42、289 步、原生中位数及 forecast 参数均与旧 1B 对照一致。没有扫描上下文、变换或分位数，也没有用模型卡榜单代替本题实测。

checkpoint revision 为 51a2812bbe449437c01b79c0e425ed578f335f5b；9,817,176,960 字节模型 SHA256 为 dc08942b20751ac906167194d4ca4aa06b4367e80aabe5f1d5153b30b874bdb9。598 字节 config SHA256 为 172904c65bb5af77a95e1a81cdd9214f4c9d983651d6dceef1375d3d09f47a36。下载、服务器上传及加载前哈希均核验；预训练权重排除出交付。

original target 是 accuracy_seed_next/runs/objective_blend/equal_average；published 是 foundation_gate_20261018/runs/final/load1000000_all_exclude_M6。增量选择要求相对两个参考都至少四项实际均值改善、多数区间改善及整体下降，逐折逐指标退步上限 2%，比值浮点容差统一为 1e-8，published 五项改善优先。

两种固定结构 × 六个保护集合，加六个纯校准对照，共 18 次 CPU 拟合。组件替换将 published 中的 Toto 1B 分量逐渐换成 2.5B，alpha∈[0,1] 且 alpha≤1+cal，等价于非负组合 (1-alpha+cal)*published+alpha*swap_big；独立加入以固定 predicted/(predicted+1000000) 函数加入 2.5B 修正，权重∈[0,0.6]。两者 cal∈[-0.005,0.005]，正则 0.001*coefficient²+0.01*cal²，优化目标为 original target 五指标相对误差均值。完整公式在 protocol.json。

DEV 是 720/864/1008。先完整登记、锁定源码和输入，再推理、拟合、冻结；空冻结即停止。CONF 是 576/1152/1439，未运行本轮对应预测。所有历史窗口此前已反复曝光且重叠，此项为复核后探索，不是独立盲测。

| 原生中位数：2.5B 相对 1B 的 DEV 平均变化 | MAE | RMSE | MAPE | M3 | M6 |
|---|---:|---:|---:|---:|---:|
| 误差下降%（负值为退步） | -1.304110 | -0.901253 | +4.089774 | -1.786262 | -1.952029 |

原生五指标相对误差的均值变化为 -0.370776%。2.5B 在 MAPE 上有改善，但另四项均值退步；这只说明本数据和本固定配置下的结果，不能推出大模型普遍更差。原始逐折评分在 runs/independent_audit.json，三折全部九分位预测均保留。

唯一非零拟合 independent_exclude_RMSE 的相对 published 平均变化：MAE +0.011095%、RMSE -0.082806%、MAPE +0.098883%、M3 +0.010785%，M6 位于零收益边界。只有三项实际改善，因此未进入确认。全部失败与六个校准对照在 runs/development.json 和 development_summary.csv。

服务器实测参数量 2,454,281,792，FP32；初始权重加载 22.685 秒。三个 DEV 单次推理记录约 1.188/0.688/0.684 秒，峰值已分配显存 11,068,408,832 字节。这些是单次运行日志，不是 20 次测速的中位数或 P95；也不包含旧融合方案全部推理。预训练总成本未知。

检查通过：所有 DEV 输入与 1B 原脚本逐点一致；实际改变起点及之后真值再预测，输出差为 0；权重重新加载再预测差为 0；第 289 步同样为 0；组件 alpha=0/1 的两个端点与原配方/完整替换对应；极端值和 alpha≤1+cal 非负边界；解析梯度和规范五指标一致；18 组 DEV 缓存独立重算通过。

先看 protocol.json、source_registration.json、runs/frozen.json、runs/model_verification.json、runs/independent_audit.json、runs/native_scale_summary.json。metadata 保存官方来源和下载回执；environment_runtime.json 与 environment_analysis.json 分别记录服务器推理和本地分析依赖。GPU 已释放。

在 competition 目录可运行 `python foundation_toto_scale_20261018/audit_scale.py` 复算已保存 DEV 结果；不需要权重或 GPU。它依赖只读 branch_transfer/branch.py 的评分代码，源哈希已锁定。需要从原始历史重做推理时，按 download_checkpoint.py 下载官方权重到 checkpoint/，使用记录的 toto-2==2.0.0 环境，再另建新实验目录登记，不能覆盖已冻结结果。

不提供无合格配方的正式候选 CSV；没有比赛提交或默认升级。checkpoint、.!!! 文件、连接辅助和缓存不纳入 manifest。
