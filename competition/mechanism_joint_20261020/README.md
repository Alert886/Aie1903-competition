# 固定机制联合：只有三项改善，空冻结

在三个单方向分支失败后另行登记：互补分组、局部IQR-Huber、统一增强三个方向非负组合，再加全局校准。总系数≤1，每方向已夹至±0.5当前预测，所以最小输出仍≥0.495当前预测。没有新增网络、预测缓存或参数网格。

六个保护集合对应6次联合拟合，另6次统一增强+校准匹配控制。联合最好的DEV平均改善0.022941%，只改善RMSE、MAPE、M3三项，MAE恰在零改进边界，M6退步0.093040%。匹配控制平均改善0.022942%，略好于联合，亦只有三项。未达到四项门槛，也没有证明新机制互补带来独立收益。

控制行名保留为`calibration_*`，但本分支的实际控制含**uniform boost和calibration两个系数**，并非纯校准；protocol和common.design的定义明确。fit.py顶层模板说明不用于解释此分支。原冻结字节不改。

独立审计重建所有方向，核对系数总和、非负保证、匹配正则/边界、规范指标、控制归因和冻结排序；12行/36份预测及指标最大差为0。三个方向依赖均按原注册SHA核验。未评分新的CONF，不更换推荐。

优先查看 `protocol.json`、`runs/development.json`、`runs/attribution.json`、`runs/frozen.json`、`audit.json`。competition目录下入口：

```text
python subspace_reliability_20261020/audit_independent.py --project mechanism_joint_20261020
```

审计拒绝覆盖既有报告，完整复核请使用独立副本。该方向是看到单分支DEV失败后的新探索，所有历史窗口均反复曝光，不称盲测。
