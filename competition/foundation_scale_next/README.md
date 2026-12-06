# 基础模型输入变换：五指标候选

保留 `asinh_c288_q35_mean`：六个历史区间相对本轮固定 quantile15 基准的五项平均误差下降 **0.454887%**，五指标均值全部改善，**5/6** 区间平均改善。相对上一轮四指标备选 `q45_three_seed_equal_average` 再改善 **0.316976%**，也是五指标均值全部改善、5/6区间平均改善。

| 参照为本轮固定基准 | MAE | RMSE | MAPE | M3 | M6 |
|---|---:|---:|---:|---:|---:|
| 误差下降 | 0.112792% | 0.405817% | 0.514650% | 0.099054% | 1.142124% |

六折平均改善不表示每一折、每一指标都改善；最大单项退步0.754620%，最差区间平均退步0.075965%。另存 `asinh_c288_q35_weakest`：平均改善0.252366%，五项均值都改善，但相对上一轮四指标备选的M6退步，不把不同参照混为一谈。

## 实验设计

输入原值、log1p、asinh三种尺度；历史长度288/2048；输出35/45/55%分位数；组合目标为平均误差或最弱指标，共36组。仅在DEV三个起点拟合有界组合、冻结两个候选，再读取另外三个起点。无确认后调参，全部失败配置在`runs/screen.json`。

胜出专家用各小区可见历史均值 `s` 缩放：`z = asinh(y / s)`，读取最近288点，预测35%分位数后以 `y_hat = sinh(z_hat) * s` 还原。35%是分位数水平，不是置信度。变换既压缩极大流量，又保留低流量附近的近似线性关系；是否有用由本次实验决定，不能从数学形式保证。

专家与当前融合通过5个预测负载平滑权重组合；权重[0,0.4]，额外校准±2%，专家与基准之间的对数差截在±log(1.5)。分组使用预测负载，不使用未来真值。未来协变量仅日内时钟。Chronos本身还有内部标准化，此处是额外的可逆变换实验。

这属于预训练融合路线，不能称为纯LSTM。纯LSTM仍见`../lstm_accuracy_next/`，其训练不接触这些预测。

## 复现

服务器目录：`/ai/aiaiai/aie1903-next-20261013/foundation_scale_next`。GPU依赖环境隔离于`.venv`；基础PyTorch环境在父目录`.venv`。权重不复制进结果包，放在`checkpoint`，由公开固定revision下载并检查SHA256。

```bash
# 在父项目目录执行。准备隔离依赖，复用父环境的PyTorch。
.venv/bin/python foundation_scale_next/bootstrap_remote.py

# 前缀扰动与逆变换检查，不启动GPU
.venv/bin/python foundation_scale_next/scale.py verify_prefix

# 对已冻结两个候选重建缺失预测；有效缓存会经过哈希检查后跳过
foundation_scale_next/.venv/bin/python foundation_scale_next/scale.py predict --stage confirmation

# 独立进程重载公开权重，在576/1008/1728三个起点复验
foundation_scale_next/.venv/bin/python foundation_scale_next/replay.py

# 汇总指标由根节点独立复算
.venv/bin/python accuracy_joint_next/finish.py
```

`scale.py search`和`confirm`是一次性冻结/确认命令，已有结果时故意拒绝覆盖。完整重做实验应复制目录再清理新副本`runs`，保留原证据；然后依次`verify_prefix`、`predict --stage development`、`search`、`predict --stage confirmation`、`confirm`。不要根据已有确认结果反复改参数后称作盲测。

当前融合基准预测依赖同级原工程，它们也通过哈希检查。`replay.py`重载本轮Chronos专家并验证组合，但基准仍取已保存预测，不能将其耗时称为所有基础模型端到端耗时。

## 交付与可信范围

- `runs/final/asinh_c288_q35_mean/candidate.csv`：主要新增候选，289行、217流量列加timestamp。
- `runs/final/asinh_c288_q35_weakest/candidate.csv`：均衡候选。
- `protocol.json`、`runs/frozen.json`：登记规则、固定权重和哈希。
- `runs/confirmation.json`、`../accuracy_joint_next/runs/independent_audit.csv`：全部指标与跨参照结果。
- `runs/prefix_checks.json`、`runs/replay.json`：前缀检查与3个起点逐位一致重载验证。
- `checkpoint_manifest.json`：固定revision `29ec3766d36d6f73f0696f85560a422f50e8498c`、两个白名单文件哈希与依赖版本。

所有历史区间已反复查看且部分重叠；本轮冻结后确认仍不等于全新盲测。隐藏测试成绩未知，不保证大幅提升。旧候选保留，未提交比赛。

依据：[Chronos-2官方模型说明](https://huggingface.co/amazon/chronos-2)、[官方代码](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py)。这里只使用其公开分位数与协变量接口，输入变换收益是本项目实测，并非论文承诺。
