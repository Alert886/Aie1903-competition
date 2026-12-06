# 闭式 Ridge 与历史检索新对照（2026-10-18）

本轮没有提高准确率，不替换现有模型。它是纯比赛数据的新增线性/非参数对照，**不是 LSTM 升级**。完成 20 组×3 开发区间，按预登记规则冻结前两组，再检验三个确认区间及训练全量候选。全部历史均被重复查看过，不能称为盲测。

| 固定候选 | 相对最佳纯 LSTM 的平均误差增幅 | 相对最新融合的平均误差增幅 | 改善的区间 |
|---|---:|---:|---:|
| candidate0 / ridge_t72_a0.1 | 12.4662% | 18.5826% | 0/6 |
| candidate1 / ridge_t24_a0.01 | 13.5716% | 19.7037% | 0/6 |

两候选五项指标均值都未胜过任一主对照。最好的 Ridge 主要差在 MAPE；近期短窗口相似的轨迹不一定有相似的未来整天形状，检索更差。这个解释是诊断推断，不是已证明的因果结论。没有据此反复修改确认区间配方，也没有进一步放大神经网络。

## 先看什么

1. `protocol.json`：方法、20组有限矩阵、选择顺序、因果边界。
2. `runs/frozen.json`、`runs/development_rank.csv`：全部开发结果及冻结前两项。
3. `runs/final_summary.json`：开发、确认、六折五指标原值及相对误差。
4. `output/jupyter-notebook/innovation.ipynb`：已执行的解释与诊断。
5. `runs/validation.json`、`runs/resource_ledger.json`：复现验证和资源记录。

## 方法与限制

- **Ridge**：288点输入池化为多尺度统计；末段24/72/288点确定过去可见的归一化；13个预测步线性基函数共享回归系数，闭式求解季节基线的对数残差。与旧的梯度训练线性模型机制不同。没有逐小区挑选外部模型。
- **检索**：48/96点原始上下文跨小区相似度，K=8/32，时钟门控无/±1小时；检索轨迹的完整289点后续必须在当前查询起点之前。仅原始数值归一化距离，没有预训练嵌入。
- 第289步的同钟点基线显式排除查询起点及以后。576折没有直接观测的训练第289步标签，模型通过共享系数外推；没有填造标签。
- 纯训练模块 `innovation.py` 不读取外部预测；旧纯LSTM与最新融合缓存仅由 `evaluate.py` 用来比较。
- 这两个算法没有随机初始化、随机分组或优化轨迹，因此没有伪造三份种子结果。已验证独立进程载入所有14份固定模型与缓存逐位一致。
- 重新求解线性方程与原缓存的最大相对数值差约3.8e-15；相同内存布局下仅修改未来后缀的重训结果逐位相同。两者与固定权重重载是不同的检查，记录在 `runs/retrain_layout_diagnostic.json`、`runs/validation.json`。

## 运行

在本目录运行，Python3、NumPy、pandas 即可做模型训练/预测；报告另需 nbformat、nbclient、ipykernel。环境具体版本在 `runs/registration.json` 与 `requirements-record.txt`。需要保留同级 `lstm_scratch/lstm_lab/core.py` 和其比赛数据；评估还需同级两套基准缓存。

```bash
python checks.py
python innovation.py search
python validate.py
python predict.py --candidate candidate0 --origin 1728 --output reproduced_candidate0.csv
```

已交付目录含冻结状态；`search` 安全复用匹配哈希的缓存。全新重现实验应复制源码、原始数据及评估基准到新目录后依次执行 `innovation.py register`、`innovation.py search`、`evaluate.py freeze`、`evaluate.py final`、`validate.py`。不要覆盖旧冻结。

全量研究CSV位于 `runs/final/candidate0/1728/candidate.csv` 和 `candidate1/1728/candidate.csv`。它们格式合格但准确率更差，**不是新的推荐提交文件**。每个模型 `model.npz` 包含可见历史、回归系数/参数配置，可不依赖预测缓存重建。未提交比赛。

## 参考

- [SearchCast 论文](https://arxiv.org/abs/2606.27282)、[官方 GitHub](https://github.com/SakanaAI/SearchCast)：闭式回归及输入处理启发。
- [DuoTS 论文](https://arxiv.org/abs/2610.03491)：历史相似轨迹与后续检索启发。
- [在线交通 Ridge 论文](https://arxiv.org/abs/2606.17613)：短预测交通回归参考；其测试时真值更新与周滞后不适用本比赛，均未采用。

前两项为近期预印本。本实现仅借鉴原则，不声称完整复现论文，也没有引入其权重、数据或预测。
