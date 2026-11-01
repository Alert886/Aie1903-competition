# Round06 复现与下载

先看 [结果与取舍](ROUND06_RESULTS_20261101.md) 和 [三个候选 CSV](submissions_20261101_round06/README.md)。Cell30 未达到本轮再降0.5%的目标；Grid273 达到。两者都尚未官网验证。

## 只复算与导出：无需 GPU

需要私有仓库访问权限。依次下载并解压以下四个 Release 的 `.tar.gz` 到同一目录，各包内根目录均为 `portal_routes_20261031/`：

1. `generalization-complete-20261101`（基础数据、旧模型与缓存）
2. `score-feedback-20261101`（上一阶段新增结果）
3. `round05-20261101`（本轮固定参考及复用分布）
4. `round06-20261101`（本轮新增权重、预测、记录）

```bash
for tag in generalization-complete-20261101 score-feedback-20261101 round05-20261101 round06-20261101; do
  gh release download "$tag" --repo Alert886/Aie1903-competition --pattern '*.tar.gz'
done
tar -xzf generalization_complete_20261101.tar.gz
tar -xzf score_feedback_20261101.tar.gz
tar -xzf round05_20261101.tar.gz
tar -xzf round06_20261101.tar.gz
cd portal_routes_20261031
python -m pip install numpy==2.4.1 pandas==2.3.3
for track in cell30 grid273; do
  TRACK="$track" python round06_export.py
done
```

Windows PowerShell 用 `$env:TRACK='cell30'; python round06_export.py`，再改为 `grid273`。归档 SHA256 和大小见 Release 及 `round06_archive_info.json`。

导出会核验冻结参考哈希，重新计算六折全部指标和去一折敏感性结果，检查CSV的289行、列序、时间戳、有限非负值与读回一致性。此入口重放缓存，不等于重新执行全部模型推理，也不是任意新数据的通用预测服务。

## 从头重做实验

沿用 `REPRODUCE_20261101.md` 的 PyTorch/CUDA 环境与已有依赖记录；这轮没有安装新训练依赖。`AIE_MODELS` 指向包含 `timesfm-3/`、`chronos-2/` 的目录。基础模型原始权重不在实验归档里。

在独立副本中运行。保留先前阶段的数据、参考与缓存，将该副本的 `runs/cell30/round06_20261101` 和 `runs/grid273/round06_20261101` 改名备份，使本轮输出目录为空；不要删掉前序参考或修改旧注册信息来绕过源码核验。

```bash
export TRACK=cell30  # 完成后改为 grid273
export AIE_MODELS=/your/models
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
python round06_basis_lstm.py
python round06_calibration.py
python round06_bias_adapter.py
python round06_boundary.py
python round06_transforms.py
python round06_joint.py
python round06_role_gate.py
python round06_checks.py
python round06_export.py
```

`joint` 的两个赛道各使用一个不同的纯模型检查点；这是已暴露历史结果上的选型，代码和结果都明确记录了选择依据。上述命令不发送比赛提交请求。

## 来源和版本

- `round06_protocol.py`：固定上轮 primary 为参考；至少四项均值改善、多数区间变好、最差单折单项退步不超过2%。
- `round06_basis_lstm.py`：随机初始化的小型LSTM，输出少量平滑季节残差系数；另有冻结随机编码器对照。
- `round06_calibration.py`：密集历史预测、去重权重与带先验的概率/位置校准；只读取预测起点之前的标签。
- `round06_bias_adapter.py`：少量偏差参数及内层时间切分拒绝检查。
- `round06_boundary.py`：固定的短期连续性/季节创新对照，本轮未采用。
- `round06_transforms.py`：asinh、平方根、日周期对数差分；第289步差分逆变换只使用自己的第1步预测，分位数相加是近似而非联合分布保证。
- `round06_joint.py`：分别验证后的联合方向，比较固定和在线拟合系数。
- `round06_role_gate.py`：按预测流量分配模型角色；包含反向角色对照，控制对照不参与候选晋级。
- `round06_checks.py`：新模型小批量学习、特征因果性及第289步检查。

实际训练使用的完整源码副本在每个赛道 `pure/source_at_training.py`，其哈希与 `pure/registration.json` 对应。当前训练入口另外修复了“缓存重跑/部分续跑覆盖旧检查记录”的记录问题；未改变模型、训练循环或预测。旧注册目录会拒绝源码不一致，故从头复现应使用上述独立空输出目录；缓存结果复算只运行 `round06_export.py`，不受影响。

失败的首次校准元数据代码、注册和异常日志保留在 Cell30 的 `calibration/failed_metadata/`。候选、失败方向和去一折敏感性都属于已暴露历史分析，不是新的独立验证集。

相关背景：[TAFAS（AAAI 2025）](https://arxiv.org/abs/2501.04970)、[SOLID（KDD 2024）](https://arxiv.org/abs/2310.14838)。本项目并非这两篇论文的完整复现。
