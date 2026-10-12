# 五指标相对误差再下降 1%：实验记录

已达到登记的历史回测目标：开发三折平均下降 **1.1355%**，冻结后另三折平均下降 **1.3918%**，六折平均下降 **1.2637%**。各折平均均改善；冻结后三折五项指标全部改善。这里比较的是同起点重建的 Chronos-2＋TimesFM＋LoRA＋时刻平滑基线，不是旧日历日 CSV 的官方成绩。

这些日期均已在旧项目中查看，且窗口重叠。分块自助法仅描述当前历史窗口的不确定性，不能消除调参选择偏差；隐藏测试集成绩未知。六折并非每折都下降 1%，最早一折下降 0.8588%。

## 最终方法

原融合预测 F 仍是主体。浅层 LightGBM 从已兑现的历史模型预测误差学习修正，辅助分支是已有的三个随机种子、各 300 次更新的 log-LSTM。两种辅助预测先限制到 `(prediction+1)/(F+1)` 在 `[1/1.5,1.5]` 内，再按 **F 的预测流量**分三档加权。未来真实流量不用于分档。

预测流量阈值为 30 万和 100 万。三个档位的树权重为 `[0.554400, 0.221852, 0.301966]`，LSTM 权重为 `[0.245600, 0.088911, 0.142221]`，原方案权重为剩余部分。完整精度参数见 `runs/frozen.json`。六个权重用开发区间优化，冻结后不再调整。

收益主要来自降低低流量时的相对误差；不能将平均降幅解释成 MAE/RMSE 各下降 1%。开发折允许的小幅退步仍存在。单个 LSTM 种子用于同一冻结配方时，六折平均收益约 1.22%—1.25%，但其中两个种子未在所有开发折满足“三项改善”门槛；最终交付用三个种子的平均。

## 实际试验与复现

试验了正则化谐波校准、历史片段检索、历史预测残差树、直接多步树、N-HiTS 启发的网络、TSMixer 启发的网络、IBM TTM 新预训练分支，以及旧 LSTM 的互补组合。网络改编并非论文完整复现。95 种预测方案进行了 760 次单分支融合评分、1,000 次双分支融合评分，随后测试 4 个六参数分档配方。完整列表保留在 `runs/`，未删除不利结果。

在本目录运行（继续使用项目已有 Python 环境）：

```powershell
python cpu_models.py
python tree_refine.py
python direct_tree.py
python screen.py
python combine.py
python gated.py
python verify_results.py
python predict_candidate.py --device cpu --out new_prediction.csv
```

`predict_candidate.py` 从已保存的树与 LSTM 权重重新推理，并使用已校验的原方案预测缓存。需要同级 `lstm_scratch` 与 `lstm_robust` 项目（交付包包含相关文件）。`finish.py predict` 会重拟合树，通常无须重复。`freeze` 为一次性命令，已有冻结文件时拒绝覆盖。

服务器另可执行 `neural.py verify`、`neural.py screen`、`ttm.py` 与 `sqrt_confirm.py`。GPU 环境未覆盖，新增预训练模型依赖放在独立 `vendor` 目录。TTM 使用官方仓库对应的固定版本权重，通过下载镜像获取。

## 文件

- `output/jupyter-notebook/frontier-results.ipynb`：已执行的实验 Notebook。
- `reports/report.html`：结果、逐项指标、失败方法、引用与限制。
- `runs/cell_217_frontier_candidate.csv`：289 行、217 小区，未提交。
- `runs/final_models/1728/tree.txt`：最终树权重；LSTM 复用 `lstm_robust` 的三个最终权重。
- `runs/verified_summary.json`：独立复算、种子敏感性、分块区间、成本。
- `protocol.json`、`gated_plan.json`、`research_sources.json`：协议、后续假设与来源。

## 工程失败记录

第一次补基准未加载 PEFT 的独立依赖目录，参数断言在训练前阻止了全量微调回退；重启时加载原目录，最终两折均精确重载。LightGBM 的 Windows 中文路径保存接口改成模型字符串写入。片段检索初次有数组维度错误，修正后重跑；修正前的树运行仍归档。TTM 自动选择 L1 分支时只有 96 步，因此改为核对官方分支后使用原生 336 步模型。上述问题与最终模型精度结果分开记录。
