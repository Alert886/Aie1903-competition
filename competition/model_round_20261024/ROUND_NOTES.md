# model_round_20261024

## 目标
在 GitHub 推荐底板 `matched_mean_exclude_M6` 上做残差/门控（DEV 拟合，CONFIRM 盲测）。

## 结果
| 轨道 | 冻结？ | ALL_SIX vs matched | 说明 |
|------|:------:|-------------------:|------|
| matched residual | **是** | **+0.040%** | seasonal + soft_peak×high + log1p α=0.08 ×0.999；DEV/CONFIRM/ALL_SIX preferred_five |
| learnable gate | 否 | +0.031%（ALL 过闸但 CONFIRM 未过 preferred） | DEV 选参后 CONFIRM 盲测失败 |

### 冻结配方
`matched__seasonal__soft_peak_high__log1p__a0.08__cal0.999`

- DEV +0.045%，CONFIRM +0.035%，ALL_SIX +0.040%（五指标均正）
- Chronos/TimesFM 残差未成为最优；季节专家 + 门控更稳
- **未覆盖**推荐 CSV；候选在 `runs/final/.../candidate_official.csv`

## 协议
超参只在 DEV 上选；CONFIRM 不参与选参。
