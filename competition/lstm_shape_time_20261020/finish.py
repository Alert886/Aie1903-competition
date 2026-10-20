"""Build a self-contained research report and execute its CPU-only notebook."""
import json
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from sync_bundle import sha

ROOT=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def main():
    rows=read("runs/all_dev_results.json")
    frozen=read("runs/frozen.json")
    budget=read("runs/budget.json")
    assert read("runs/independent_audit.json")["passed"] and read("runs/composition_audit.json")["passed"]
    actual=[r for r in rows if not r["diagnostic_only"]]
    best=min(actual,key=lambda x:x["comparisons"]["current_pure"]["mean_ratio"])
    composition=read("runs/composition_audit.json")
    drift=max(x["maximum_relative"] for x in composition["historical_iid_zero_replay"])
    summary=dict(status=frozen["status"],trained_runs=18,checkpoints=36,actual_DEV_candidates=2,
        selected=[x["id"] for x in frozen["candidates"]],best_actual_DEV_candidate=best,
        GPU_seconds=budget["charged_seconds"],no_external_training_signal=True,
        current_pure_reference="lstm_paired_sampling_20261020/runs/final/iid_zero/equal_average",
        CONF_read=False,old_recommendation_changed=False,
        historical_control_maximum_relative_difference=drift,
        conclusion="No candidate qualified; stop at DEV." if not frozen["candidates"] else "One fixed recipe qualified; confirmation requires a parent global freeze.")
    (ROOT/"delivery_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")
    table=["| 配方与步数 | 相对当前纯冠军 | 相对匹配零辅助 | 相对 pure9 | 改善指标/窗口 | 最差退步 |",
           "|---|---:|---:|---:|---|---:|"]
    for row in rows:
        c=row["comparisons"]
        p=c["current_pure"]
        table.append(f"| {row['id']} | {p['mean_gain_percent']:+.6f}% | {c['matched_zero']['mean_gain_percent']:+.6f}% | "
                     f"{c['pure9']['mean_gain_percent']:+.6f}% | {p['improved_metrics']}/5；{p['winning_windows']}/3 | "
                     f"{p['worst_regression_percent']:+.6f}% |")
    decision=("本轮为空冻结；没有候选同时通过当前纯冠军与匹配对照要求，不进入 CONF 或正式起点训练，也不产生新的比赛 CSV。旧纯模型和发布融合推荐保持原样。"
              if not frozen["candidates"] else
              "本轮冻结一个纯候选，暂未读取 CONF。固定确认必须先取得父级全局冻结，不能把 DEV 成绩视为最终升级。")
    content=f"""# 纯 LSTM 形状与时点辅助监督

{decision}

本轮只有原始比赛数据和随机初始化权重。它是 [DILATE，NeurIPS 2019](https://arxiv.org/abs/1909.09020) 的小规模改编，参考[官方实现](https://github.com/vincent-leguen/DILATE)；没有外部模型预测、权重或蒸馏。新辅助损失使用同一起点的已可见训练标签；此前失败的一致性方案约束的是不同起点的输出，两者机制不同。

{chr(10).join(table)}

正数表示平均相对误差下降，负数表示变差。所有值仅来自 DEV `[720,864,1008]`，不是六折结论。主参考是上一轮 IID 三种子纯组合；pure9 是更早的纯组合，二者不可混称。零辅助配方仅为匹配归因控制，不参与新候选选型。

100 步 DILATE 的 MAE、RMSE、M6 均值分别改善约 0.0383%、0.0768%、0.0582%，但 MAPE 退步 0.2389%、M3 退步 0.0112%，最终总体变差，三个开发窗口均未胜出。250 步的零辅助对照自身已退步约 0.4831%，说明延长训练的泛化退步并非 DILATE 独有；DILATE 又比这个匹配对照差约 0.0345%。这些结果支持保留较短训练，不能证明所有形状损失都无效。

零辅助 100 步相对旧 IID 的整体差仅约 `4.17e-7` 个百分点，但 9 次重训的正常分量不是逐位一致，最大相对输出差 `{drift:.3g}`。因此严格区分重训漂移与固定权重重载：后者 36 次均为零差。DILATE 的退步明显大于这次对照漂移，不能归因于同量级的数值抖动。

## 固定实验

2 配方 × 3 种子 × 3 DEV = 18 次随机初始化训练，固定保存 100/250 步，共 36 个权重；实际候选仅 2 个。normal_peer_season 网络、主损失、AdamW、学习率、采样和 dropout 流保持不变。两臂都计算主梯度与辅助梯度，唯一区别是辅助范数比例 0 或 10%；最终统一裁剪到 1.0。

预测和训练真值先在 log1p 空间以训练前缀的逐小区标准差缩放，再按 12 点聚合。只使用完整可见的小时块，未见标签与不完整块在聚合前排除，第 289 步仍保留原主损失。辅助由 0.8 的形状项和 0.2 的时间项组成，gamma=0.01，两项按可见长度归一化。时间项通过 Gibbs 路径的期望计算，CPU 已与完整路径枚举和 soft-DTW 梯度公式核验。

正常分量先做三个种子的等权预测平均，再替换已有纯组合的固定 normal 槽位，最后应用原来的波动门控。没有更改其余成员、组合系数或逐窗选择模型。选型要求当前纯冠军至少 4 项均值、整体和多数窗口改善，最差单项退步不超过 2%，容差 `1e-8`；同时必须在整体和多数 DEV 窗口优于同一步数的零辅助对照。

## 先看什么

1. `output/jupyter-notebook/shape-time.ipynb`：已执行的教学分析与结果。
2. `protocol.json`、`runs/registration.json`：固定矩阵及源码/数据/参考缓存 SHA。
3. `runs/all_dev_results.json`、`runs/frozen.json`：完整成功或失败结果与冻结判定。
4. `runs/cpu_checks.json`、`runs/audit_cuda.json`、`runs/independent_audit.json`、`runs/composition_audit.json`：因果边界、36 次固定权重重载、指标/配方复算。
5. `runs/models/`、`runs/final/`：所有权重、三个种子及固定组合平均的开发预测。

## 重现

保持完整项目目录关系，安装 `runs/dependencies.json` 中记录的依赖。以下从项目根目录执行：

```bash
python -B lstm_shape_time_20261020/check_alignment.py
python -B lstm_shape_time_20261020/checks.py
python -B lstm_shape_time_20261020/audit.py
python -B lstm_shape_time_20261020/audit_composition.py
python -B lstm_shape_time_20261020/predict_frozen.py --candidate iid_dilate10_step100 --origin 720 --out replay.npy
python -B lstm_shape_time_20261020/delivery.py verify
```

审计命令会写本目录的审计文件，请在工作副本中执行，原交付保持封存。`predict_frozen.py` 只需 NumPy，验证输入哈希、重算三种子组合后输出对应 DEV 的原始字节；它不是新的隐藏测试预测器。训练入口 `runner.py screen` 会检查授权与注册源，已有完整运行会直接核对后跳过；`runner.py cuda_audit` 重做 36 次 GPU 重载。CPU `evaluate.py select` 只允许首次冻结，不覆盖已有冻结。

未来确认封装已预先实现为 `runner.py confirm_train`、`runner.py confirm_audit` 和 `evaluate.py confirm`，必须非空冻结与父级全局授权；本轮{"" if frozen["candidates"] else "空冻结，"}不应调用它们。

## 成本与局限

本轮记账 {budget["charged_seconds"]:.3f} 秒（{budget["charged_seconds"]/3600:.6f} GPU 小时），包含注册训练和重载审计。辅助损失带来明显额外计算，不代表更大网络。DILATE 强调曲线形状与时点，而比赛评价逐点误差，两者并不必然一致。事后 DTW 距离降低不能解释为可实现的预测收益。两个配方只检验整个形状/时点辅助机制，不能进一步把结果归因于其中某一个分量。

所有历史窗口均已被项目查看且有重叠，不能称为盲测或独立统计样本。固定权重 CUDA 重载逐位一致，与不同平台的重训轨迹是否逐位一致是不同要求；前者逐权重验证，后者只诊断记录。最终以 `delivery_manifest.json` 的源、预测和权重 SHA 为准。
"""
    (ROOT/"README.md").write_text(content,encoding="utf-8",newline="\n")
    nb=nbformat.v4.new_notebook()
    nb.metadata.kernelspec=dict(display_name="Python 3",language="python",name="python3")
    cells=[
        nbformat.v4.new_markdown_cell("# 纯 LSTM：形状与时点辅助监督\n\n固定矩阵、原始数据训练、DEV-only 结论。"
            " [论文](https://arxiv.org/abs/1909.09020)与[官方实现](https://github.com/vincent-leguen/DILATE)。"
            "本 Notebook 读取已保存结果，不启动训练。"),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json, hashlib\nimport numpy as np\nimport pandas as pd\n"
            "cwd=Path.cwd().resolve()\nROOT=next(p for p in [cwd,*cwd.parents] if p.name=='lstm_shape_time_20261020')\n"
            "def read(p): return json.loads((ROOT/p).read_text(encoding='utf-8'))\n"
            "reg=read('runs/registration.json')\n"
            "for p,h in reg['sources'].items(): assert hashlib.sha256((ROOT.parent/p).read_bytes()).hexdigest()==h\n"
            "print('Registered source hashes verified:',len(reg['sources']))"),
        nbformat.v4.new_code_cell("protocol=read('protocol.json')\n"
            "pd.DataFrame(protocol['recipes'])"),
        nbformat.v4.new_markdown_cell("## 辅助项的直觉\n\n逐点误差会同时惩罚峰值大小与时间偏移。"
            "soft-DTW 比较可变对齐路径下的形状，时间项再惩罚较远的对齐；原主损失继续固定真实时点。"
            "本轮只比较同一起点的预测与已可见标签，不要求不同预测起点必须一致。"
            "每 12 点聚合，先移除未见标签和不完整块，第 289 步仍由主损失监督。"),
        nbformat.v4.new_code_cell("diagnostic=read('research/alignment_diagnostic.json')\n"
            "print(diagnostic['caveat'])\npd.DataFrame(diagnostic['rows'])[['origin','oracle_cost_reduction_percent','cells_reduced_more_than_10percent']]"),
        nbformat.v4.new_code_cell("checks=read('runs/cpu_checks.json')\n"
            "print('Prefix/mask/reload:',checks['passed'])\n"
            "print('Small-batch learning:',checks['small_batch_learning'])\n"
            "read('runs/alignment_cpu_checks.json')"),
        nbformat.v4.new_code_cell("rows=read('runs/all_dev_results.json')\n"
            "table=[]\nfor row in rows:\n"
            " for ref,c in row['comparisons'].items():\n"
            "  table.append(dict(candidate=row['id'],reference=ref,gain_percent=c['mean_gain_percent'],"
            "improved=c['improved_metrics'],windows=c['winning_windows'],worst=c['worst_regression_percent'],"
            "eligible=row['qualifies']))\npd.DataFrame(table)"),
        nbformat.v4.new_code_cell("folds=[]\nfor row in rows:\n"
            " for origin,ratio in zip([720,864,1008],row['comparisons']['current_pure']['ratios']):\n"
            "  folds.append(dict(candidate=row['id'],origin=origin,**dict(zip(['MAE','RMSE','MAPE','M3','M6'],100*(1-np.array(ratio))))))\n"
            "pd.DataFrame(folds)"),
        nbformat.v4.new_code_cell("print('Freeze:',read('runs/frozen.json')['status'])\n"
            "print('GPU seconds:',read('runs/budget.json')['charged_seconds'])\n"
            "print('Independent audit:',read('runs/independent_audit.json')['passed'])\n"
            "print('CUDA checkpoints:',read('runs/audit_cuda.json')['count'])\n"
            "print('Composition audit:',read('runs/composition_audit.json')['passed'])\n"
            "print('No CONF is scored by this notebook.')"),
        nbformat.v4.new_markdown_cell("所有收益均标明相对哪个参考。相对零辅助控制有效不等于升级当前纯冠军。"
            "本轮最多两项 DEV 候选，未扩大网格；历史验证已曝光且重叠。"
            "是否进入固定确认仅按冻结门槛决定。"),
    ]
    nb.cells=cells
    path=ROOT/"output/jupyter-notebook/shape-time.ipynb"
    NotebookClient(nb,timeout=120,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute()
    nbformat.write(nb,path)
    print(json.dumps(dict(summary_sha256=sha(ROOT/"delivery_summary.json"),README_sha256=sha(ROOT/"README.md"),
                         notebook_sha256=sha(path),code_cells=sum(c.cell_type=="code" for c in nb.cells))))


if __name__=="__main__":
    main()
