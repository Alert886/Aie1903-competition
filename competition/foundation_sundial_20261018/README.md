# Sundial 固定采样对照：未产生新候选

本轮完成 4 个输入配置、每个配置 3 个开发起点、每起点 3 个固定随机种子；随后完成 48 个专家融合与 6 个匹配校准对照。**全部新增专家权重和校准系数均精确为 0，DEV 冻结为空，保留已发布方案。未运行 CONF、最终起点或生成比赛 CSV。**

本轮所有历史区间早已多次用于研究且相互重叠。这是明确登记的后续探索，不是独立盲测，不构成隐藏测试集上的效果保证。没有上传或提交比赛预测。

## 先看这些文件

- `delivery_summary.json`：结论、8 个原生专家和逐种子诊断、算力记录。
- `runs/development.json`：完整 54 次拟合，包括全部失败和匹配校准对照。
- `runs/frozen.json`：空选择列表；`runs/independent_audit.json`：独立聚合、指标及公式重算。
- `protocol.json`、`source_registration.json`：有限矩阵、数据及源码绑定。
- `runs/model_verification.json`：未来数据修改、权重重载及第 289 步检查。
- `median_compat_amendment.json`、`archives/pre_median_compat/`：评分前兼容修订及原失败记录。

## 方法和结果

官方 Sundial 128M 是从分布中采样未来轨迹的开源预测模型。本轮仅做零样本推理，不微调；每个小区独立输入最近 288 或 576 点，分别使用 raw / log1p，共 4 个固定配置。

随机种子固定为 42、1903、2026，每种子 128 条轨迹，总共 384 条。raw 在每条轨迹上执行 `max(x,0)`；log1p 先以 float64 执行 `expm1`，遇到溢出即失败，再执行 `max(x,0)`。没有按标签选择的上限裁剪。先合并全部种子，再计算原流量空间的 mean 或 NumPy median；384 为偶数，median 使用中间两条的平均，不能与 torch 的 lower-middle median 混用，也不能平均三个种子的中位数。

开发起点为 720、864、1008。下表为原生点预测相对已发布 Toto 融合方案的五指标平均相对误差**增加**，越小越好；这些原生预测没有校准或融合。

| 输入 | 均值点预测 | 中位数点预测 |
|---|---:|---:|
| raw，288 点 | 86.0042% | 75.6888% |
| log1p，288 点 | 66.1192% | 59.3146% |
| raw，576 点 | 51.1026% | 41.8073% |
| log1p，576 点 | 20.4519% | 15.5221% |

最接近已发布方案的 `log1p_c576_median`，MAE、RMSE、MAPE、M3、M6 分别增加 **7.3503%、4.0460%、54.9958%、6.1266%、5.0919%**，五项均值与三个区间都未获胜。它的三个单种子平均误差分别增加 15.5513%、15.5953%、15.8023%，合并采样降低了一些采样噪声，但没有改变结论。

主要矛盾是百分比误差，尤其 MAPE。更长历史和中位数在本轮降低了该误差，但仍明显高于现有方案。部分 raw 专家可改善 RMSE 方向，例如 raw_c576_mean 原生 RMSE 平均改善约 0.077%；同时 MAPE 明显恶化，不能满足四项平均改善的要求。最接近的 log1p 中位数专家，在已发布方案附近增加其权重，五项平均误差的一阶方向全部变差。相关梯度保存在 `delivery_summary.json`，只是失败解释，没有用于扩展搜索。

固定融合公式为：

```text
p = g + w * g/(g+1e6) * (expert-g) + cal*g
w ∈ [0,0.6]，cal ∈ [-0.005,0.005]
penalty = 0.001*w² + 0.01*cal²
```

`g` 始终是 `foundation_gate_20261018/runs/final/load1000000_all_exclude_M6`。目标参考仍是 `accuracy_seed_next/runs/objective_blend/equal_average`。逐折每项同时约束两个参考的退步不超过 2%；保护五项或五种四项子集的 DEV 均值。两个参考都需至少四项均值改善、整体改善、多数窗口获胜；五项优先，比例容差固定 1e-8。

54 次 SLSQP 均成功退出，全部回到原方案。因此不存在“最佳非零候选”，新增收益为 **0**。报告中的原目标 DEV 改善约 1.11018% 是现有发布方案本身的成绩，绝不是 Sundial 带来的新增改善。发布方案六折相对原目标仍约改善 0.870623%，本轮没有重新评估或改变它。

## 可复现边界

输入只读取预测起点以前的历史流量，无未来真实流量、跨小区未来值或日历协变量。第 289 点就是官方单次生成结果的第 289 点。4 个配置在起点 720、种子 42 上各做了完整 217 小区的未来修改和 checkpoint 重载复验，所有输出及第 289 步最大差异均严格为 0。

原生数组位于 `runs/samples/<config>/<origin>/seed<seed>.npy`，形状 `[217,128,289]`、float32、保留原模型域；同名 JSON 绑定输入 float32 SHA、每批 RNG key、协议、源码、样本 SHA。批大小固定 8；RNG key 为 `seed+1000003*origin+1009*start_cell`。`runs/forecasts/` 保存全部合并及逐种子 mean/median，形状 `[289,217]`。

Linux 原生采样的重复和 CUDA 重载要求逐位一致，已通过；跨平台重算 float64 `expm1` 则涉及数学库末尾数位差异。父审计在 Windows 重算 raw 聚合仍逐位一致，log 逆变换聚合使用 `rtol=1e-14, atol=0`，逐项记录实际偏差（例如约 9.31e-10 流量单位、3.86e-16 相对差）。这只用于跨平台聚合审计，不改变模型重复标准、筛选比例容差或排名。

本次使用 FP32，torch strict deterministic、SDPA MATH、禁用 TF32、`CUBLAS_WORKSPACE_CONFIG=:4096:8`。最初 GPU 调用在任何样本落盘和任何评分之前失败：官方内部 `median(dim=1)` 的 CUDA indices 内核不支持当前 PyTorch 严格确定性模式。修订只用 `TorchFunctionMode` 将这一个 bookkeeping median 调用移到 CPU，再返回原 device/dtype，保留 lower-middle、indices、dim、keepdim 语义。含奇偶、ties、keepdim 的小张量对照通过；官方源码及权重未改，全局确定性未关闭、容差未放宽。

固定官方 `ts_generation_mixin.py` 第 192 行已保存原始 samples，195 行 median 仅构造后续反馈，238 行返回 samples；289 步不超过单 patch 的 720 步，不需要反馈产生第二块预测。官方内部的 lower-middle median 与我们的最终 384 样本 NumPy median 是两个不同步骤。旧协议、源码及 smoke 保存在 archives，四配置在统一新绑定下重新执行。

实际参数量 128,329,680。独立 `.venv-sundial` 使用 transformers 4.40.1、huggingface-hub 0.24.7、tokenizers 0.19.1，只读复用 torch 2.14.1/CUDA 13.0；未修改旧环境。36 组 217×128×289 采样各耗时 1.909–2.466 秒，合计约 70.14 秒；首组 2.466 秒，最大峰值约 0.630 GiB。权重加载约 1.230 秒。这些是本组件的采样记录，不含已有融合模型的全链路推理，也不是正式 20 次测速。

## 运行

以下命令在 `competition` 目录（本目录上级）运行。先通过仓库下载器恢复 history 数组和原训练数据；缓存审计无需预训练权重或 GPU。它使用项目原有 NumPy/SciPy/Pandas 环境：

```bash
python foundation_sundial_20261018/audit_sundial.py
python foundation_sundial_20261018/summarize.py
```

全量重新推理需要按 `download_public.py` 固定 revision 下载官方权重、配置和受审阅的自定义源码，并按 `bootstrap_runtime.py` / `install_support.py` 创建独立环境。不得覆盖现有冻结目录；在独立工程副本中保留记录，再重新生成运行输出。原实验执行顺序：

```bash
python foundation_sundial_20261018/cpu_checks.py
python foundation_sundial_20261018/run_sundial.py smoke
python foundation_sundial_20261018/run_sundial.py dev
python foundation_sundial_20261018/fit_sundial.py verify
python foundation_sundial_20261018/fit_sundial.py search
python foundation_sundial_20261018/fit_sundial.py freeze
```

冻结为空时停止，不执行 confirmation。检查点、wheel、临时传输 ZIP、缓存和未知 `.!!!` 文件不进入共享交付；原始采样及预测数组进入 history Release。失败结果限定于本轮固定矩阵和融合方式，不意味着该模型在所有数据或所有设计上都无效。

## 官方来源与固定版本

- [论文 Sundial](https://arxiv.org/abs/2502.00816)
- [官方实现 thuml/Sundial](https://github.com/thuml/Sundial)，commit `3ef03b8c3804f64a506e57101a173470040aaece`。
- [官方权重 thuml/sundial-base-128m](https://huggingface.co/thuml/sundial-base-128m)，Apache-2.0，revision `3212e42564493f520593e5414af4367fc4b49226`。
- 权重 513,341,448 字节，SHA256 `414435b508391f92afadd2aaeec418c806776aeccbce12e638d73a139ca5ca78`。

论文或榜单表现仅用于选择研究方向；上述比赛结论全部来自本项目保存的开发期输出。
