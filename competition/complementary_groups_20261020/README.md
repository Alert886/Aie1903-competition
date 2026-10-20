# 互补注意力分组：空冻结

12份新DEV原生预测与18次固定融合拟合完成。互补分组、随机交换sham和纯校准均选择零修正；未产生候选，未进入CONF，当前推荐不变。

保留旧matched的第一个seed42分组；其他两份分组从原划分开始，每份提出固定2000次标签交换，只接受能够减少“与既有分组重复同组的小区对”的交换。sham使用同样提案次数和初始组大小，接受任意跨组交换。它保持分组容量，优化的是组合覆盖代理，不保证预测误差独立，也不是地理图或已证实的精度收益。

独立审计验证：分组只使用起点前576点；三个DEV的未来1e12替换、前缀截断与记录分组逐位一致；组大小、交换前后代价及12份原生SHA均匹配。已保存的GPU未来替换、重载、标签重命名、隔组干预均为0差；独立审计本身没有重复启动GPU。18行/54份固定预测与五指标独立复算差为0。

先看 `protocol.json`、`runs/groups/`、`runs/native_verification.json`、`runs/development.json`、`runs/frozen.json`、`audit.json`。在competition目录的独立审计入口为：

```text
python subspace_reliability_20261020/audit_independent.py --project complementary_groups_20261020
```

报告拒绝覆盖；复核请在独立副本操作。原始fit.py顶层说明沿用可靠性/频域模板，但实际机制以本目录protocol、common.py和native.py为准，冻结源码未改。目录内未知`.!!!`文件未读取/执行，不属于交付。

所有窗口重复曝光，结果属于历史探索，无盲测或比赛提交声明。
