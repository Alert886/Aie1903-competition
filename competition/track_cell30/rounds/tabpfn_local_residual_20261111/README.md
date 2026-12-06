# 本地 TabPFN-v2 因果残差（第九个尝试）

实际本地模型已跑通，但未达到接受门槛。861/1150池化五项误差下降 `0.007056% / 0.007056% / 0.087697% / 0.007056% / 0.007056%`，最弱项低于事前登记的0.1%。直接evaluate已内置FIT前置门禁，因此没有生成1439输入/模型，没有读取1439或legacy分数，没有正式CSV、官网提交或有效提升。

本轮解决F15旧记录中的真实执行缺口：旧云端流程缺token、旧本地流程出现Windows socket错误。本次在Linux5090上用明确的公开TabPFN-v2权重和tabpfn9.2.0离线推理，完成861/1150×1903/42四个上下文模型。**这是本地tabular PFN对基础预测特征的上下文校准，不是完整TabPFN-TS流水线，也不是参数微调。**

输入复用第七轮仅工作日前缀的81维特征。每个Cell按固定种子均匀抽68行，共2040行，训练最大标签严格小于当前预测起点；没有按真实流量筛样，没有future_y。两个种子不是两个独立验证集。

MAE/RMSE头为模型原生中位数/均值的物理还原及非负投影；三项百分比头是21分位离散支持上的逆流量加权中位数，缺少掩码支持时回退固定参考。这些近似动作不能称作原生连续分布的精确百分比风险输出。NPZ的native_mean/native_median字段已经是物理量，不能再次反标度。

五个融合系数之和约0.1847101，实际FIT最大扰动约1.83387%。1150的MAE/RMSE及掩码项仍有退步，不能将池化小幅下降称为稳定泛化。三角色独立审查完成，核对了输入重建、采样边界、模型与依赖身份、输出头、物理分位支持、池化统计和隔离执行。结论一致：保留原底座，不提交。

## 复现

CUDA环境及依赖见`trained/environment.json`，环境构造的具体修正和上游归属见`ENVIRONMENT_NOTES.md`。下载脚本只取固定公开v2文件，不会替换成默认3.5或调用云端。

```powershell
py -3 download_checkpoint.py
py -3 prepare.py
```

在记录的CUDA环境中，从本目录运行：

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TABPFN_NO_BROWSER=1 DO_NOT_TRACK=1 python run_pfn.py --smoke --origins 861
CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TABPFN_NO_BROWSER=1 DO_NOT_TRACK=1 python run_pfn.py --origins 861 1150
```

之后运行`study.py select`与`study.py evaluate`。不得覆盖已冻结输入/预测/selection，复现请使用独立输出副本。公开checkpoint由来源和摘要重建，不重复放入Git；仓库保存完整输入、固定教师支持与指标，足够进行数值复算。

如果以后要测试原生TabPFN-TS，应另行登记每Cell完整时间上下文、官方时间特征流水线与当前68行/Cell基础预测特征校准的区别；不能拿本轮当原生TabPFN-TS已经成功或失败的证据。当前不追加系数或门槛搜索。
