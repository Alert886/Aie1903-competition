# 继续优化：以新五指标候选为基准

先看 [RESULTS.md](RESULTS.md) 和已执行的 [分析 Notebook](output/jupyter-notebook/shape-review.ipynb)。独立复算与留用结论分别保存在 `runs/independent_audit.json`、`runs/retention_decision.json`。

本轮直接比较上一轮保留的 `asinh_c288_q35_mean`。相对更旧 quantile15 的累计收益另列，不能重复算作本轮新增提升。

三条路线：`../lstm_midband_next` 从零训练LSTM、处理可见训练标签中的中流量损失与偏差；`../fusion_margin_next` 用固定专家比较负载/跨度门控和更均衡的组合目标；本目录测试预测曲线的局部平滑及低频收缩。纯LSTM不使用外部预测训练。

本目录32组包括两个仅校准对照，以及Gaussian/median/DCT的有界修正，分别最大化平均或最弱指标收益。滤波只使用最后72个可见观测及完整的289步预测，不读取未来真实观测。滤波跨预测步利用的是模型已预测的数值；它不等同于读取未来答案。

各分支仅用720/864/1008开发起点选型，冻结最多两个；联合阶段再按登记的18组组合三路冻结专家。联合冻结之前不读取三条分支本轮的576/1152/1439确认分数。预测最终起点1728，旧CSV保留，不提交比赛。

全局组合系数使用DEV标签，而输入特征只读历史前缀。所有历史窗口已反复曝光、且相互重叠；本轮不是独立时间盲测，不能把六折当六个独立统计样本。

最终保留规则在运行确认前已经写入 `audit.py`：直接对新基准，优先五项均值全部改善、至少4/6区间平均改善、最大单项退步≤2%；无五项候选时才选四项备选。合格候选按平均收益排序，未通过则保留原方案。

```bash
# 单次登记和筛选，已存在冻结文件时拒绝覆盖
python shape.py register
python shape.py verify
python shape.py search
python joint.py register
python joint.py bind --manifest development_packet.json
python joint.py search
# 联合冻结后才执行分支确认和绑定确认输入
python shape.py confirm
python joint.py confirm --manifest confirmation_packet.json
python audit.py --manifest audit_packet.json
```

复现冻结联合候选的最终 CSV（从已绑定、逐个校验哈希的专家预测重新组合，不重新训练或调参）：

```bash
python predict_frozen.py --candidate all_g5_weakest --origin 1728 --output runs/reproduced-candidate.csv
```

完整模型训练及专家预测生成见 `../lstm_midband_next/README.md` 与 `../fusion_margin_next/README.md`。上述复现命令依赖项目内已保存的专家预测，因此需要整个实验项目，而非只下载这个目录。新输入数据应重新登记实验与生成专家预测，不能直接套用旧缓存。

算法参考仅为标准算子接口：[SciPy Gaussian](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html)、[median](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html)、[DCT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dct.html)。本项目实测其预测修正收益，不宣称论文已保证提升。
