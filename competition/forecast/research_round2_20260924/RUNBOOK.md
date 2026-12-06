# 第二轮实验运行说明

目前状态：CPU 审查和检索原型已执行；GPU 代码仅通过 dry-run，等待服务器认证及真实运行环境核验。

## 本机重现

以下命令在 PowerShell 使用已验证的本机解释器。无需安装新依赖。重跑原型会重写本研究目录内的同名实验结果，不会修改正式候选。

```powershell
$taskPython = 'C:\Users\poror\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
& $taskPython -X utf8 'Z:\数据竞赛\forecast\research_round2_20260924\audit_cursor.py'
& $taskPython -X utf8 'Z:\数据竞赛\forecast\research_round2_20260924\check_round2.py'
& $taskPython -X utf8 'Z:\数据竞赛\forecast\research_round2_20260924\retrieval_pilot.py'
& $taskPython -X utf8 'Z:\数据竞赛\forecast\research_round2_20260924\block_diagnostics.py'
```

本次记录环境为 Python 3.12.14、NumPy 2.3.5、Pandas 3.0.1。随机种子为 20260924；检索本身无随机采样，分组与 bootstrap 使用固定种子。正式审查应运行 LIVE 模块的 `audit_cursor.py`，不只运行第一轮辅助实现的 `self_check()`。

## 服务器前置检查

先完成有效登录，在已有模型环境中检查：

```bash
nvidia-smi
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name()); print(torch.cuda.get_device_capability()); print(torch.ones(4, device='cuda').square().sum().item())"
python -m pip show numpy pandas chronos-forecasting timesfm
```

这些命令不修改环境。若 CUDA 小张量失败，先查找服务器已有的兼容环境。平台镜像名称不能证明实际解释器版本；不要仅凭标签重装 Torch。脚本需要 Python 3.10+、Pandas 2.0+；不同模型可用不同环境，但每个模型的 base 与变体必须使用同一环境、权重及代码。所有 GPU 推理串行运行，不停止其他用户进程。

将本研究目录和正式辅助文件放在同一个项目布局中：

```text
forecast/
  common.py
  dump_chronos.py
  dump_new_models.py
  data/cell_217_train.csv
  data/cell_217_test.csv
  research_round2_20260924/...
```

下面的路径是需要替换的占位示例，尚未核实服务器实际目录。`PROJECT` 指向上述 forecast 目录，另外两个变量指向已有完整模型目录。`PY_CHRONOS` 和 `PY_TIMESFM` 指向各自已有解释器。不会自动下载权重。

```bash
PROJECT='/absolute/path/to/forecast'
CHRONOS_CHECKPOINT='/absolute/path/to/existing/chronos-2'
TIMESFM_CHECKPOINT='/absolute/path/to/existing/timesfm-3'
PY_CHRONOS='/absolute/path/to/chronos/environment/bin/python'
PY_TIMESFM='/absolute/path/to/timesfm/environment/bin/python'
RESEARCH="$PROJECT/research_round2_20260924"
CACHE="$RESEARCH/aligned_cache_run1"
EVALUATION="$RESEARCH/aligned_evaluation_run1"
```

先用支持 NumPy/Pandas 的解释器 dry-run：

```bash
"$PY_CHRONOS" "$RESEARCH/aligned_gpu.py" --data-dir "$PROJECT/data" --model chronos --mode cross --origins 288 576 864 1152 test --dry-run
"$PY_TIMESFM" "$RESEARCH/aligned_gpu.py" --data-dir "$PROJECT/data" --model timesfm --mode grouped --origins 288 576 864 1152 test --dry-run
```

## A. 先做基线，并测量一次实际耗时

先只跑最早一折，观察显存、速度和量化输出形状，再补选型折。每个缓存必须带同名 JSON。已存在的缓存不会静默覆盖。

```bash
"$PY_CHRONOS" "$RESEARCH/aligned_gpu.py" --data-dir "$PROJECT/data" --output-dir "$CACHE" --model chronos --mode base --model-path "$CHRONOS_CHECKPOINT" --origins 288
"$PY_TIMESFM" "$RESEARCH/aligned_gpu.py" --data-dir "$PROJECT/data" --output-dir "$CACHE" --model timesfm --mode base --model-path "$TIMESFM_CHECKPOINT" --origins 288
"$PY_CHRONOS" "$RESEARCH/aligned_gpu.py" --data-dir "$PROJECT/data" --output-dir "$CACHE" --model chronos --mode base --model-path "$CHRONOS_CHECKPOINT" --origins 576
"$PY_TIMESFM" "$RESEARCH/aligned_gpu.py" --data-dir "$PROJECT/data" --output-dir "$CACHE" --model timesfm --mode base --model-path "$TIMESFM_CHECKPOINT" --origins 576
```

脚本记录 Python/包版本、权重 SHA-256、实际设备、Torch CUDA、推理设置、显式分组、输入数据与输出哈希。对于本地权重，上游 revision 未知会如实注明；有内容哈希不等于已经识别了 Hugging Face commit。

若模型运行因 API 不匹配失败，应先核对实际包源码。修订运行脚本后，用一个新输出目录重建需要比较的基线与变体，避免混用不同源码版本。

## B. 固定四个候选，只在选型折比较

三种 GPU 变体都仅运行起点 576。第四种 CPU 检索融合由评估器直接生成。

```bash
"$PY_TIMESFM" "$RESEARCH/aligned_gpu.py" --data-dir "$PROJECT/data" --output-dir "$CACHE" --model timesfm --mode symmetric --model-path "$TIMESFM_CHECKPOINT" --origins 576
"$PY_TIMESFM" "$RESEARCH/aligned_gpu.py" --data-dir "$PROJECT/data" --output-dir "$CACHE" --model timesfm --mode grouped --model-path "$TIMESFM_CHECKPOINT" --origins 576
"$PY_CHRONOS" "$RESEARCH/aligned_gpu.py" --data-dir "$PROJECT/data" --output-dir "$CACHE" --model chronos --mode cross --model-path "$CHRONOS_CHECKPOINT" --origins 576
"$PY_CHRONOS" "$RESEARCH/evaluate_aligned.py" tune --data-dir "$PROJECT/data" --cache "$CACHE" --output-dir "$EVALUATION"
```

评估器会生成 `tune.json` 和 `frozen.json`。它与本次 CPU 原型的季节性基线试验是不同实验：这里必须读取真实的新大模型缓存。

基线是两模型 0.4/0.5 的等权混合，再用更早对齐预测误差拟合 0.5 强度的同钟点修正。GPU 变体保持这份基线修正不变，只替换一个模型的推理机制；检索候选固定为 75% 基线 + 25% 检索修正后的季节性预测。四种候选不同时组合。

## C. 只确认被冻结的一个候选

若 `frozen.json` 的 `chosen` 为 null，本轮到此结束。

否则先运行起点 864 的 Chronos/base 和 TimesFM/base（将 A 中命令的 `--origins` 改为 `864`），再按冻结结果补一个变体：

| chosen | 额外推理 |
|---|---|
| timesfm_symmetric | TimesFM / symmetric / origin 864 |
| timesfm_grouped | TimesFM / grouped / origin 864 |
| chronos_cross | Chronos / cross / origin 864 |
| retrieval_mix25 | 无额外 GPU 推理 |

```bash
"$PY_CHRONOS" "$RESEARCH/evaluate_aligned.py" confirm --data-dir "$PROJECT/data" --cache "$CACHE" --output-dir "$EVALUATION"
```

确认失败，不补评其他候选，不改冻结文件，不开展本轮审计。以失败记录结束该轮。再开的研究轮次要记录历史尝试，不能声称同一个确认集重新变得独立。

## D. 确认通过后才做审计

按 C 的相同模型组合，仅将起点改为 1152，然后运行：

```bash
"$PY_CHRONOS" "$RESEARCH/evaluate_aligned.py" audit --data-dir "$PROJECT/data" --cache "$CACHE" --output-dir "$EVALUATION"
```

审计结果不能用于重新选择候选或调参。这个工具永远不会自动替换正式候选，也没有排行榜提交功能。

`aligned_gpu.py --origins test` 可在以后生成正式时段的单模预测，但本次交付**不包含自动发布新候选的步骤**。起点 1440 的窗口只有 288 个已知标签，没有被冒充成第五个完整 289 步评分窗口。
