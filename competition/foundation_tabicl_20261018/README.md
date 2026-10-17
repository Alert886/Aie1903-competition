# TabICLv2 时间特征回归与匹配树模型对照

本目录研究一个尚未用于本项目的模型家族：把每个小区的已知时间戳及历史周期特征组成表格，让 TabICLv2 从历史样本预测未来 289 点。模型权重来自官方公开预训练模型；这属于外部模型融合路线，不属于从零训练的 LSTM。

当前状态以 `runs/delivery_summary.json` 为准；文件尚未生成表示实验尚未完成。不能把已发布底座相对旧目标的已有收益当成本轮新模型收益。所有历史窗口均多次曝光且互相重叠，本轮是预先限定规模的历史探索，不是独立盲测。

## 先读什么

- `protocol.json`：评分前登记的输入、权重、54 组有限拟合与保留规则。
- `runs/delivery_summary.json`：完成后的结果与是否允许升级；空冻结则不会生成确认区间预测。
- `runs/development.json`、`runs/frozen.json`：所有成功和失败拟合、固定候选顺序。
- `runs/confirmation.json`：仅开发阶段存在合格候选时生成。
- `runs/independent_audit.json`：独立公式重算、输入绑定及最终保留规则审计。
- `runs/cpu_smoke.json`、`runs/gpu_smoke.json`：合成数据接口、未来突变和重新加载检查，不包含比赛准确率。

## 设计与边界

固定四种输入：最近 576 点或全部可见前缀，各使用原始流量或 `log1p`；只取模型的中位数点预测。特征使用官方默认 `IndexEncoder + DatetimeEncoder + AutoPeriodicEncoder`。FFT 候选周期仅从历史目标中提取；未来 289 行目标强制为空，仅时间戳可知，不包含其他小区未来真值。

同时运行相同四种特征矩阵的 LightGBM-L1 对照，用来区分收益来自表格基础模型还是时间特征。两类均可成为候选；若只有树模型获胜，只能归因于该回归方案，不能声称 TabICL 有贡献。没有对预训练模型进行微调。

各专家使用固定的两参数融合：`p=(1+cal)*g+w*g/(g+1e6)*(q-g)`。其中 `g` 是已发布预测，`q` 是本轮专家，`w∈[0,0.6]`，`cal∈[-0.005,0.005]`。每个专家拟合全部五项或五种四项保护子集，共 48 组，加 6 组仅校准对照。保护指标开发均值至少改善 0.01%；逐折单指标对两套参考均不得恶化超过 2%，比值数值容差为 `1e-8`。

开发起点为 720、864、1008；确认起点为 576、1152、1439。开发阶段最多冻结两个候选，优先五项实际改善；确认后按冻结顺序保留首个合格候选，不按确认分数重新排序。升级要求对两套参考均满足：至少四项平均指标改善、总体平均误差下降、多数窗口平均改善、最坏单项退步不超过 2%。达到本次 1% 目标还须相对旧目标整体至少降低 1%。父级另在分支评分前登记了跨家族排序规则：本分支冻结后先等待统一 `global_frozen`，再执行确认；默认发布的取舍以父级统一顺序为准，本目录不自动替换发布版本。

## 本地运行与复现

在 `competition` 目录（本目录的上级；原工作区为“数据竞赛”目录）运行以下命令。若在 GitHub 项目根目录运行，脚本路径应加 `competition/` 前缀。不要在归档目录直接重跑会覆盖结果的命令，应复制到独立工作目录并保留所需既有参考预测及数据。

```bash
python foundation_tabicl_20261018/download_public.py
python foundation_tabicl_20261018/restore_runtime_wheel.py
# 单独环境依赖及安装过程见 bootstrap_environment.py、repair_environment.py 和 environment_audit.json
python foundation_tabicl_20261018/run_tabicl.py cpu_smoke
python foundation_tabicl_20261018/gpu_smoke.py
python foundation_tabicl_20261018/run_tabicl.py dev
python foundation_tabicl_20261018/fit_tabicl.py verify
python foundation_tabicl_20261018/fit_tabicl.py search
python foundation_tabicl_20261018/fit_tabicl.py freeze
python foundation_tabicl_20261018/audit_tabicl.py
python foundation_tabicl_20261018/summarize.py
```

只有非空冻结才执行 `run_tabicl.py confirmation` 和 `fit_tabicl.py confirm`，随后再次独立审计和摘要。审计脚本不调用拟合器或其预测函数；从保存数组自行计算 MAE、RMSE、MAPE、M3、M6，并复核 54 组约束和冻结顺序。`audit_tabicl.py --self-test` 仅运行合成数值检查。

运行源与模型、数据的 SHA256 在 `source_registration.json` 与协议中固定。`fit_tabicl.py` 首行说明保留了复用脚手架的旧文字；实际实现为本协议的非负 TabICL/树模型混合，文件字节已冻结，不能为改文字而破坏登记绑定。

对 TabICL，重复检查会重新读取固定预训练权重；对 LightGBM，检查是从相同历史样本与固定参数重新拟合树模型。通用 metadata 中的 `reload_first_cell_max_error` 对后者表示重复拟合一致，不是读取已经保存的树权重。树模型可从固定数据、依赖和脚本再训练，预测数组另行保存供直接重播。

## 依赖、隐私与第三方文件

使用独立 `.venv-tabicl`，只通过 `.pth` 读取原 PyTorch 依赖；未升级原有环境。全部推理在本机服务器执行，比赛数据不上传模型服务。显式指定已校验的本地权重、关闭自动下载和遥测，下载完成后启用离线模式。

`requirements-observed.txt` 记录本轮主要依赖版本；实际 Python 版本、PyTorch CUDA 构建及模块路径以 `environment_audit.json` 为准。它不把其他环境的所有间接依赖都当成本项目必要依赖。`model_inventory.json` 记录权重文件大小和 state_dict 张量元素数，后者包含缓冲区，不能直接当作精确的可训练参数量。

`research/package` 是固定 PyPI wheel 的检查副本，`research/source` 是固定 GitHub 修订的检查副本，不是需要安装的项目代码。两者分别保留原始 LICENSE；主代码及权重 BSD-3-Clause，预测适配代码 Apache-2.0。分享时若保留这些副本，必须同时保留对应 LICENSE。`research/*.whl`、`checkpoint`、虚拟环境、连接辅助脚本和未知 `.!!!*` 文件不作为源码交付。权重可通过固定下载脚本重新获取并校验。

环境安装期间仅修复了独立环境内 joblib 非运行时测试资源导致的复制失败，以及缺失的 psutil；原始失败日志和安装记录保留。`environment_audit.json` 核对官方 wheel 的 91 个 Python 文件与实际安装内容逐字节一致。

论文与实现来源：[TabICLv2 论文](https://arxiv.org/abs/2602.11139v2)、[官方代码](https://github.com/soda-inria/tabicl)、[官方权重](https://huggingface.co/jingang/TabICL)、[表格基础模型时间序列适配的前期研究](https://arxiv.org/abs/2501.02945)。引用仅提供方法依据，不证明本赛题会提升。

<!-- COMPLETED_RESULT -->
## 本轮完成结果

All frozen candidates failed ALL6 requirements; published default remains unchanged.

54 组拟合中，可冻结候选为 2 个；最终升级：否；达到相对旧目标 1%：否。

以下为各家族开发阶段相对**已发布方案**平均误差最小的拟合，仅供诊断；未通过规则的行不能作为升级。

| 家族 | 配方 | 平均误差下降 | 改善指标数 | 改善窗口数 | 合格 |
|---|---|---:|---:|---:|---|
| tabicl | `tabicl_raw_c576_exclude_M3` | 0.000000% | 0/5 | 0/3 | 否 |
| lightgbm | `lightgbm_raw_c576_exclude_M6` | 0.104666% | 4/5 | 2/3 | 是 |

正数表示误差降低，负数表示退步。仅校准对照、零专家权重及优化约束未通过者全部保留；确认区间不参与新权重选择。
