# 新模型引入轮 · 2026-10-20

依据 `review_20261019/REASSESSMENT.md`，本轮只做三项有限研究：

1. **CatBoost vs LightGBM**（同特征 / `scale_l1` / 控制容量）
2. **FlowState r1.1** 零样本（raw/log1p × 288/576，`scale_factor=1/12`）
3. **ModernTCN 启发卷积编码器**（替换既有 normal 头 LSTM 编码器）

当前默认融合底座仍是 `distribution_balanced_exclude_none`。新专家只用固定小权重 `α∈{0.05,0.10,0.20}` 叠到 G（或 G 缺失时的季节/CT 锚点），并保留校准控制。

## 本地缺口

当前账号无法拉取私有 Release `Alert886/Aie1903-competition`。因此：

- Chronos/TimesFM 缓存缺失时，树模型自动使用 **seasonal geometric** 锚点（写入 `protocol_trees.json` / `complete.json` 的 `anchor_mode`）。
- 多起点 G 的 `.npy` 缺失时，DEV 融合以锚点为 provisional base；`1728` 若有 `candidate_official.csv` 则用之。
- 恢复 artifacts 后重跑同一命令即可切到 `chronos_timesfm` 模式，无需改代码。

```powershell
# 有权限时
python scripts/download_artifacts.py --profile latest
# 另需 history 包中的 lstm_scratch/runs/main/reference/chronos_*.npy 与 timesfm_*.npy
```

## 安装

```powershell
cd competition/model_round_20261020
pip install -r requirements.txt
# ModernTCN（可选）
pip install torch --index-url https://download.pytorch.org/whl/cpu
# FlowState（可选）
pip install "granite-tsfm @ git+https://github.com/ibm-granite/granite-tsfm.git"
```

## 运行

```powershell
# 仅树对照（优先）
python run_pipeline.py --tracks trees

# 或分步
python catboost_trees.py register
python catboost_trees.py train
python catboost_trees.py confirm   # 仅当 frozen.json 存在

python flowstate_infer.py register
python flowstate_infer.py infer --device cpu

python modern_tcn.py register
python modern_tcn.py train --device cpu
```

## 门槛（沿用项目规则）

DEV：至少四项均值改善、五项平均下降、至少 2/3 窗改善、单折单项退步 ≤2%。  
CatBoost 还需在同 family/alpha 下优于匹配 LightGBM，才计为「算法引进」收益。  
最多各冻结 1 个 CatBoost / FlowState 候选。

## 产出

| 路径 | 含义 |
|---|---|
| `runs/trees/screen_vs_anchor.json` | 专家相对锚点 |
| `runs/trees/fuse_dev.json` | α 融合 + 校准控制 |
| `runs/trees/frozen.json` | 正式升级的 CatBoost 配方（需对真实 G） |
| `runs/trees/audit_candidate.json` | 审计用候选（不算升级默认 CSV） |
| `runs/flowstate/` | FlowState 推理与融合 |
| `runs/modern_tcn/` | 编码器对照 |
| `runs/round_conclusion.json` | 本轮结论摘要 |

保留原推荐 CSV：`../temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none/candidate_official.csv`。

## 2026-10-20 本机执行结果

- **树对照已训练完**（12 次）：相对季节锚点，LightGBM dynamic ≈+9.08%，CatBoost dynamic ≈+6.71%。CatBoost **未超过**匹配 LightGBM，且 DEV 无真实 G `.npy`，**不升级默认 CSV**。
- **ModernTCN smoke**：origin=720、100 step；`modern_tcn` loss≈3.06，`lstm` control≈3.04。完整 3×DEV×300 可用 `python modern_tcn.py train`。
- **FlowState**：协议已登记；`granite-tsfm` 已装。本机拉取 `ibm-research/flowstate@r1.1` 权重时 HuggingFace 连接被重置，推理待网络恢复后执行 `python flowstate_infer.py infer`。
