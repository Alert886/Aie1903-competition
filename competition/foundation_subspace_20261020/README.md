# 随机小区分组的固定多种子平均

这是 Ward 分组实验结束后登记的新假设：随机限制小区间的注意力交互，再对不同分组的预测取平均，可能降低短历史下不稳定的跨小区依赖。不是先挑一个效果好的随机种子。

两个固定家族：

- `matched_mean`：保留历史 Ward 四组的大小，随机打乱成员；
- `balanced_mean`：使用 55/54/54/54 的四组，再随机打乱成员。

两者均固定种子 42、1903、2026，三份预测等权平均。仅使用预测前 576 点产生分组；Toto 权重冻结，推理采用 FP32、确定性的 MATH SDPA。取非负中位数预测，与同设置的联合预测相减，再以有界残差加入原融合模型。

```text
q = mean(Toto(group_seed42), Toto(group_seed1903), Toto(group_seed2026))
d = clip(g/(g+1e6) * (q - Toto(joint)), -0.5*g, 0.5*g)
p = g + alpha*d + calibration*g
```

18 次开发拟合后冻结两个候选及其顺序，见 `runs/frozen.json`。全局确认授权和源码绑定见 `../innovation_round_20261020/global_frozen.json`。确认阶段不重新优化参数。

文件：

- `protocol.json` / `source_registration.json`：数据、权重、源码及搜索范围；
- `native.py` / `confirm_native.py`：开发与确认的原生推理及未来替换、组隔离、重载检查；
- `fit.py` / `confirm.py`：开发拟合和冻结后的确认；
- `runs/confirmation.json`：若已完成，包含六区间、双基准的最终结果；
- `../innovation_round_20261020/final_audit.json`：父级独立复算与保留决定。

从工程根目录运行。完整原生推理需要恢复 Toto 环境和固定权重，方法见 `../fusion_recovery_20261020/README.md`；纯 CPU 结果复现以总体交付的 `predict_frozen.py` 为准。脚本拒绝覆盖已有实验预测。

```bash
python foundation_subspace_20261020/native.py
python foundation_subspace_20261020/fit.py
# 仅在完整全局冻结、源码绑定和GPU检查完成后：
python foundation_subspace_20261020/confirm_native.py
python foundation_subspace_20261020/confirm.py
```

这是已有随机子空间思想与 Toto 小区注意力分组接口的组合适配。收益须经匹配控制和多区间检验，不能仅凭开发分数宣称有效。六区间重叠且历史上反复曝光，均不是独立盲测。
