# 在 Mac 上使用这套预测工程

解压后进入 `aie1903-forecast`。需要 Python 3.11 或更新版本。CPU 评分和季节性回测只依赖 NumPy 与 pandas：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=2" "pandas>=2"
python research_20260924/validation_primitives.py
python research_round2_20260924/check_round2.py
```

当前候选是 `results/cell_217_candidate.csv`，289 行，尚未提交。训练和测试表在 `data/`。

以下脚本用相对路径，在 Mac 上可以直接跑：`common.py`、`build_cpu_preds.py`、`run_cpu.py`、`try_plans.py`、`try_round2.py`，以及 `research_round2_20260924/`、`research_round3_20260924/` 里带命令行参数的评估脚本。LightGBM 路线还需要 `python -m pip install lightgbm`。

`dump_chronos.py`、`dump_new_models.py`、`dump_round2.py`、`dump_toto.py`、`gpu_chronos.py` 和 `*.sh` 里写死了 Linux 服务器路径 `/root/aie1903`。它们不会在 Mac 上直接找到模型和数据。大模型权重不在这个压缩包里。要对齐推理，用 `research_round2_20260924/aligned_gpu.py`，并自行提供 Chronos-2 与 TimesFM-3 的本地目录。Mac 上没有 NVIDIA GPU 时，这些模型只能走 CPU，而且需要单独安装 `torch`、`chronos-forecasting` 和 `timesfm`。

这个包不包含 SSH 密码。不要把预测文件交到任何排行榜，除非之后明确要求提交。
