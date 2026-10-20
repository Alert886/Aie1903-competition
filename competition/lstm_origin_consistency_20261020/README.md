# 相邻起点预测一致性：纯 LSTM 有限实验

空冻结，停止于 DEV。未运行新 CONF，也未生成全量权重或候选 CSV。

最低平均误差的实际候选是 `aligned_cosine10_step100`。相对当前纯冠军平均变化 **+0.093941%**（正数为改善），5/5 项均值改善、2/3 个区间改善，最坏单项退步 0.267070%。它相对同起点配对、同步数零正则控制变化 -0.001223%；这些是不同参照，不能互换。完整 14 行、84 个比较见 `runs/comparisons.csv`。

本轮主参照为 `volatility_subsets_20261019` 的 `gated_t300000_cell_block_exclude_M3`，即旧75/25纯组合加固定波动门控。只替换组合中0.525的normal成员，其他纯模型成员和门控参数不变。**没有读取外部模型预测进行训练或选型**。用户随后明确全局目标为相对旧固定混合基准累计达到1%；本轮纯模型内部变化不能直接加到混合模型的累计收益上。

诊断行 `paired_zero_step100` 相对当前纯冠军改善 0.095159%，五项均值改善、2/3窗口改善；`iid_zero_step100` 改善 0.072695%。但 paired 相对 IID 只改善 0.021626%，仅2/5指标和1/3窗口改善，尚不能说配对采样稳定优于IID。两行均为预登记诊断对照，不在本轮事后转正。父级可另立协议检验普通监督训练的收益与互补性，原空冻结保持不变。

100步时，一致性最好的实际候选仍略差于不加一致性项的配对控制，证据不支持将上述收益归因于一致性。250步时，各实际候选相对当前纯冠军全部退步；例如 cosine30 比同步数配对控制改善0.025094%，却仍比冠军差0.188322%。较弱控制上的改善没有转化为最佳纯模型升级。

## 机制与可证伪假设

对起点相隔12行的一对窗口，将较早预测的第13–289项，与较晚预测的第1–277项比较：两者指向同一绝对时间。辅助项惩罚这种预测修订，不惩罚一条预测曲线内部的尖峰。只有位于本折训练前缀内的共同目标参加辅助项；两份监督标签同样严格遮罩。

保留原normal LSTM、原NLL及五误差辅助监督目标。辅助梯度范数最多是主梯度的10%或30%；保护版另外乘正的梯度余弦，冲突时不使用。它只是局部欧氏梯度保护，不能保证AdamW实际一步或泛化误差必然改善。

7配方×3种子×3开发折，共63次随机初始化训练；固定100/250步得到8个实际候选、6个诊断行。三种子42/1903/2026先等权平均，再按预登记规则选型。paired-zero、IID-zero、错位配对是诊断对照，不能事后转正。所有配方两个同步dropout的forward、两个gradient计算、一个AdamW更新，学习率1e-4。

原论文依据：[IJF2026 / arXiv](https://arxiv.org/abs/2409.18267)、[作者官方代码](https://github.com/daan-caljon/Dynamic-N-BEATS-S)。本轮是将已发表的稳定性原则适配纯LSTM和小样本任务，不声称发明新算法。APTF和FrAug只做阅读，未加入本矩阵。`research/prior_inventory.json`记录29个历史纯目录、377个源码/协议文件查重。

## 如何查看与复现

先看 `output/jupyter-notebook/origin-consistency.ipynb`，再看 `runs/all_dev_results.json`、`runs/frozen.json` 和 `protocol.json`。`runs/models/配方/种子/起点/`保存126份可安全重载权重、预测及完整采样/RNG摘要。原协议与所有源文件的SHA见 `runs/registration.json`。

```bash
python -B checks.py                         # CPU正确性检查，无参数更新
python -B run_stage.py                      # 已登记GPU训练与126重载检查；需有效GPU授权记录
python -B verify_gate.py                    # Linux原冠军逐位回放
python -B evaluate_v2.py                    # 固定DEV评价；不读CONF
python -B audit_v2.py                       # Linux独立严格审计
python -B audit_v2.py --allow-cross-platform-roundoff  # Windows独立审计
```

需要同级 `lstm_accuracy_next/accuracy.py`、`lstm_pure_next/pure_lstm.py`、`lstm_scratch/lstm_lab/core.py`和原始CSV。评价还需要登记清单中的12个旧纯DEV预测数组；全部为纯模型来源。`verify_gate.py`另需两个旧门控源码；`prefix_diagnostic.py`另需6个旧none权重，均在交付清单分别列明。不要在已封存目录重新训练；复现时复制为新目录并保留原记录。Notebook只读取结果，不启动训练。

训练环境为Python3.12.15、PyTorch2.11.0+cu128、NumPy2.4.1、pandas2.3.3；本地Notebook用Python3.13.5和CPU版PyTorch2.11.0。完整依赖与CUDA设置见 `runs/dependency_versions_remote.json`、`runs/dependency_versions_local.json`、`runs/remote_environment.json`。已开启cuDNN确定性并关闭TF32，但没有开启所有算子的全局deterministic_algorithms，不能将当前严格重载通过扩称为任意硬件重训都逐位相同。

## 正确性与限制

CPU检查覆盖配对后仅剩6个可见标签、篡改遮罩占位标签后loss与全部梯度逐位不变、未来前缀污染、289步对齐、保存重载及梯度范数边界。126份CUDA权重重载和未来替换均逐位一致。GPU本轮占用 465.478 秒（0.129299小时），已释放。

两个评分前维护记录完整保留：取消不必要的lambda<=1限制以避免10%/30%候选重合；另存v2恢复门控乘法括号，原注册源不修改。Linux原冠军3折及新组合严格逐位回放；Windows的exp与Linux有数个ULP差，本地公式审计使用1e-14相对容差，实际最大误差另存，所有缓存与权重仍按SHA严格校验。选择容差始终1e-8。

开发区间重叠且历史上反复查看，不是盲测或独立统计样本。较稳定未必较准确，必须通过当前纯冠军和匹配零正则的双重门槛；不凭训练损失或稳定性分数宣布成功。
