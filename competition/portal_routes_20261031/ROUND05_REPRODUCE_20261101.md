# 下一轮 0.5% 目标：复现入口

本轮结果见 `ROUND05_RESULTS_20261101.md`，可提交格式的文件见 `submissions_20261101_round05/`。这里只生成文件，不访问比赛提交接口。

## 固定参考与数据

- Cell30：上一轮 `paired_decision_20261101` 的四指标候选。
- Grid273：上一轮 `robust_lstm_bridge_20261101` 的 LSTM 增益候选。
- 使用保存的七组预测数组直接比较，哈希在每个赛道 `runs/<track>/round05_20261101/protocol.json`。不是把较弱旧版临时换成参考。
- 六个历史起点为 576、720、864、1008、1152、1439；1728 为正式预测起点。长度均为 289。
- 六折都已反复用于研究，不是独立留出集；历史改进不是官网提升。

## 下载与仅复算结果

仓库需有私有访问权限。先恢复 `generalization-complete-20261101` 的基础快照，再恢复 `score-feedback-20261101`，最后覆盖本轮 `round05-20261101` 的增量快照；压缩包内根目录均为 `portal_routes_20261031/`。在同一目录解压，最后使用当前 Git 版本的代码。大模型权重不在这些压缩包中；**读取现成预测、重算指标和导出 CSV 不需要大模型权重或 GPU**。

```bash
gh release download generalization-complete-20261101 --repo Alert886/Aie1903-competition --pattern '*.tar.gz'
gh release download score-feedback-20261101 --repo Alert886/Aie1903-competition --pattern '*.tar.gz'
gh release download round05-20261101 --repo Alert886/Aie1903-competition --pattern '*.tar.gz'
# 按以上先后顺序解压三个归档；具体文件名和 SHA256 见各 Release。
cd portal_routes_20261031
python -m pip install numpy==2.4.1 pandas==2.3.3 scipy
for track in cell30 grid273; do
  TRACK="$track" python round05_export.py
done
```

Windows PowerShell 使用 `$env:TRACK='cell30'; python round05_export.py`，然后设置为 `grid273` 再运行。导出会重新核验参考哈希、候选指标、289 行、列序、时间戳、非负有限值和 CSV 读回一致性。训练依赖按归档中的环境锁定文件恢复；以上 CPU 依赖仅用于读缓存复算，不代表完整训练环境。

## 完整实验次序

沿用 `REPRODUCE_20261101.md` 的 CUDA/PyTorch 环境，以及 `OFFICIAL_FEEDBACK_20261101.md` 的基础模型恢复流程。大模型位置由 `AIE_MODELS` 指向，里面包含 `chronos-2/` 与 `timesfm-3/`。本轮等权分布池复用上一轮 Toto 缓存，不能在缺失缓存时静默忽略该专家。

对每个赛道，在项目目录运行：

```bash
export TRACK=cell30  # 完成后改为 grid273
export AIE_MODELS=/your/models
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
python round05_quantile_lstm.py
python round05_foundation.py
python round05_ablation.py
python round05_expected_risk.py
python round05_diagnostics.py
python round05_lowflow_diagnostic.py
python round05_fusion.py
python round05_export.py
```

已有完整训练会核验注册信息并跳过，不重新消耗 GPU。需要重新训练时，应在独立副本中移走本轮运行目录，保留两条固定参考及上一轮依赖缓存；不要删除旧实验来强行通过注册检查。

## 各文件职责

|文件|职责|
|---|---|
|`round05_protocol.py`|冻结参考及目标；统一五指标相对误差比较|
|`round05_quantile_lstm.py`|随机初始化的点预测 LSTM、有序分位数 LSTM；两种子、三检查点|
|`round05_foundation.py`|Chronos/TimesFM 原尺度和对数尺度预测分布及点决策|
|`round05_ablation.py`|点决策与不确定性收缩的匹配消融|
|`round05_expected_risk.py`|去掉二次 RMSE 近似的分布风险求解消融，含收敛检查|
|`round05_diagnostics.py`|同一组训练窗口的损失、外部历史区间误差和分位区间覆盖率|
|`round05_lowflow_diagnostic.py`|只用于评价的低/中/高流量 MAPE 贡献归因；真值分组不进入预测|
|`round05_fusion.py`|先分别拟合两个分支，再联合；只用各预测起点之前已可见的标签|
|`round05_export.py`|比较独立分支和联合分支，生成主候选与明确标注的备选|

## 版本与正确性

本轮修复了严格确定性插值辅助函数的缓存创建上下文：即便第一次调用发生在推理模式，缓存常量也能用于后续反向传播。首次预检查失败时尚未完成训练，原失败源码、注册信息和日志另行保留。旧实验使用旧 Git/Release 版本恢复；本轮辅助函数哈希变化不应通过修改旧注册文件来掩盖。

每个检查点都验证重新加载预测完全一致；分位数单调、未来数据修改不影响预测、不可见标签修改不影响损失、小批量可学习检查在两赛道分别运行。融合优化器有数值梯度和已知改善方向检查。训练日志中的耗时不是标准化测速：部分基础模型推理与 LSTM 训练并行，因此本轮不宣称速度提升。
