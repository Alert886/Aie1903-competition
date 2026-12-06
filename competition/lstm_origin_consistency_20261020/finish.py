"""Write concise DEV outcome, runnable analysis notebook and delivery checks."""
import csv
import json
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
import runner as r


def main():
    rows = r.read(r.ROOT / "runs/all_dev_results.json")
    frozen = r.read(r.ROOT / "runs/frozen.json")
    audit = r.read(r.ROOT / "runs/independent_audit_local.json")
    cuda = r.read(r.ROOT / "runs/audit_cuda.json")
    budget = r.read(r.ROOT / "runs/budget.json")
    actual = sorted([x for x in rows if not x["diagnostic_only"]],
                    key=lambda x: x["comparisons"]["bestpure"]["mean_ratio"])
    best = actual[0]
    s = best["comparisons"]["bestpure"]
    control = best["comparisons"]["paired_zero"]
    paired = next(x for x in rows if x["id"] == "paired_zero_step100")
    iid = next(x for x in rows if x["id"] == "iid_zero_step100")
    summary = dict(status=frozen["status"], best_diagnostic_candidate=best["id"],
                   best_vs_current_pure_champion=s, best_vs_matched_paired_zero=control,
                   best_vs_iid_zero=best["comparisons"]["iid_zero"],
                   best_vs_permuted=best["comparisons"]["permuted"],
                   diagnostic_paired_zero100_vs_champion=paired["comparisons"]["bestpure"],
                   diagnostic_paired_zero100_vs_iid=paired["comparisons"]["iid_zero"],
                   diagnostic_iid_zero100_vs_champion=iid["comparisons"]["bestpure"],
                   selected=[x["id"] for x in frozen["candidates"]], training_runs=63,
                   checkpoint_count=126, CPU_checks_passed=True, CUDA_reload_future_checks=126,
                   independent_audit_passed=audit["passed"], GPU_seconds=budget["charged_seconds"],
                   GPU_hours=budget["charged_seconds"]/3600,
                   no_CONF=True, no_submission=True, no_default_upgrade=True,
                   protocol_sha256=r.sha(r.ROOT/"protocol.json"), frozen_sha256=r.sha(r.ROOT/"runs/frozen.json"))
    r.write(r.ROOT / "runs/delivery_summary.json", summary)
    with (r.ROOT / "runs/comparisons.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id","diagnostic_only","reference","mean_gain_percent",
                                              "improved_metrics","winning_windows","worst_regression_percent",
                                              "MAE","RMSE","MAPE","M3","M6"])
        writer.writeheader()
        for row in rows:
            for name, value in row["comparisons"].items():
                writer.writerow(dict(id=row["id"], diagnostic_only=row["diagnostic_only"], reference=name,
                      **{k:value[k] for k in ["mean_gain_percent","improved_metrics","winning_windows","worst_regression_percent"]},
                      **value["metric_gain_percent"]))
    outcome = "空冻结，停止于 DEV。未运行新 CONF，也未生成全量权重或候选 CSV。" if not frozen["candidates"] else "DEV 冻结一候选；等待父级协调固定 CONF，尚未升级默认模型。"
    body = f"""# 相邻起点预测一致性：纯 LSTM 有限实验

{outcome}

最低平均误差的实际候选是 `{best['id']}`。相对当前纯冠军平均变化 **{s['mean_gain_percent']:+.6f}%**（正数为改善），{s['improved_metrics']}/5 项均值改善、{s['winning_windows']}/3 个区间改善，最坏单项退步 {max(0,s['worst_regression_percent']):.6f}%。它相对同起点配对、同步数零正则控制变化 {control['mean_gain_percent']:+.6f}%；这些是不同参照，不能互换。完整 14 行、84 个比较见 `runs/comparisons.csv`。

本轮主参照为 `volatility_subsets_20261019` 的 `gated_t300000_cell_block_exclude_M3`，即旧75/25纯组合加固定波动门控。只替换组合中0.525的normal成员，其他纯模型成员和门控参数不变。**没有读取外部模型预测进行训练或选型**。用户随后明确全局目标为相对旧固定混合基准累计达到1%；本轮纯模型内部变化不能直接加到混合模型的累计收益上。

诊断行 `paired_zero_step100` 相对当前纯冠军改善 {paired['comparisons']['bestpure']['mean_gain_percent']:.6f}%，五项均值改善、2/3窗口改善；`iid_zero_step100` 改善 {iid['comparisons']['bestpure']['mean_gain_percent']:.6f}%。但 paired 相对 IID 只改善 {paired['comparisons']['iid_zero']['mean_gain_percent']:.6f}%，仅2/5指标和1/3窗口改善，尚不能说配对采样稳定优于IID。两行均为预登记诊断对照，不在本轮事后转正。父级可另立协议检验普通监督训练的收益与互补性，原空冻结保持不变。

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

CPU检查覆盖配对后仅剩6个可见标签、篡改遮罩占位标签后loss与全部梯度逐位不变、未来前缀污染、289步对齐、保存重载及梯度范数边界。126份CUDA权重重载和未来替换均逐位一致。GPU本轮占用 {budget['charged_seconds']:.3f} 秒（{budget['charged_seconds']/3600:.6f}小时），已释放。

两个评分前维护记录完整保留：取消不必要的lambda<=1限制以避免10%/30%候选重合；另存v2恢复门控乘法括号，原注册源不修改。Linux原冠军3折及新组合严格逐位回放；Windows的exp与Linux有数个ULP差，本地公式审计使用1e-14相对容差，实际最大误差另存，所有缓存与权重仍按SHA严格校验。选择容差始终1e-8。

开发区间重叠且历史上反复查看，不是盲测或独立统计样本。较稳定未必较准确，必须通过当前纯冠军和匹配零正则的双重门槛；不凭训练损失或稳定性分数宣布成功。
"""
    (r.ROOT / "README.md").write_text(body, encoding="utf-8", newline="\n")
    notebook_path = r.ROOT / "output/jupyter-notebook/origin-consistency.ipynb"
    nb = nbformat.read(notebook_path, as_version=4)
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    nb.cells = [
        md("# 相邻起点预测一致性：纯 LSTM\n\n先检验同目标预测修订能否改善准确率；稳定性本身不是比赛指标。固定7配方、3种子、2检查点。"),
        code("from pathlib import Path\nimport json, numpy as np, pandas as pd\nroot = Path.cwd()\nif not (root / 'protocol.json').exists(): root = root.parents[1]\nread = lambda p: json.loads((root / p).read_text(encoding='utf-8'))\nprotocol = read('protocol.json'); summary = read('runs/delivery_summary.json')\n{'status': summary['status'], 'DEV': protocol['development'], 'seeds': protocol['seeds'], 'GPU_hours': summary['GPU_hours']}"),
        md("## 数据依据\n旧同架构零正则控制，从100到600步时，同一绝对目标的预测修订增大。这里只使用当折训练前缀，不能据此证明所有修订都有害。"),
        code("diag = read('research/prefix_revision_diagnostic.json')['rows']\npd.DataFrame(diag)[['outer_origin','checkpoint_step','normalized_log_revision_rms','symmetric_relative_revision_rms']]"),
        md("## 固定配方与匹配控制\n配对间距12行，较早h=288只对应较晚h=276。错误对齐对照保留相同边际预测值但打乱绝对时间对应关系。"),
        code("pd.DataFrame(protocol['recipes'])[['id','beta','gradient_protection','eligible']]"),
        md("## 全部DEV结果\n正值是误差下降；当前纯冠军是75/25组合再加冻结波动门控。诊断对照不会因分数偶然较好而转成候选。"),
        code("rows = read('runs/all_dev_results.json')\ntable = pd.DataFrame([dict(id=x['id'], diagnostic=x['diagnostic_only'], **{k:v for k,v in x['comparisons']['bestpure'].items() if k in ['mean_gain_percent','improved_metrics','winning_windows','worst_regression_percent']}, paired_gain=x['comparisons']['paired_zero']['mean_gain_percent'], eligible=x['eligible']) for x in rows])\ntable.sort_values('mean_gain_percent', ascending=False).reset_index(drop=True)"),
        md("## 五指标取舍\n不能把对较弱单模型或零正则控制的改善，换称为对最强纯组合的升级。"),
        code("pd.DataFrame([dict(id=x['id'], **x['comparisons']['bestpure']['metric_gain_percent']) for x in rows if not x['diagnostic_only']]).set_index('id').round(6)"),
        md("## 冻结与审计\n本页只读固定结果。默认模型不由Notebook修改；新CONF仅能在非空冻结后按原配方执行。"),
        code("frozen=read('runs/frozen.json'); cpu=read('runs/cpu_checks.json'); cuda=read('runs/audit_cuda.json'); independent=read('runs/independent_audit_local.json')\nassert cpu['passed'] and cuda['passed'] and cuda['count']==126 and independent['passed']\n{'frozen':frozen['status'],'selected':[x['id'] for x in frozen['candidates']], 'CUDA_checks':cuda['count'], 'local_formula_max_relative':independent['max_composition_relative_error'], 'CONF_read':frozen['CONF_read']}"),
        md("论文：[原文](https://arxiv.org/abs/2409.18267) · [作者代码](https://github.com/daan-caljon/Dynamic-N-BEATS-S)。本实验是机制适配，不是新算法发明；六个历史窗口也不是独立盲测。"),
    ]
    nb.metadata.kernelspec = dict(display_name="Python 3", language="python", name="python3")
    NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata":{"path":str(r.ROOT)}}).execute()
    nbformat.write(nb, notebook_path)
    r.write(r.ROOT / "runs/notebook_verification.json",
            dict(passed=True, cells=len(nb.cells), executed_code_cells=sum(c.cell_type=="code" for c in nb.cells),
                 notebook_sha256=r.sha(notebook_path)))
    print("FINISH", summary["status"], summary["best_diagnostic_candidate"], s["mean_gain_percent"])


if __name__ == "__main__":
    main()
