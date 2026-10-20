"""Write fixed-result documentation and execute a read-only analysis notebook."""
import json
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
read = lambda p: json.loads((ROOT/p).read_text(encoding="utf-8"))


def main():
    results = read("runs/confirmation_results.json")
    audit = read("runs/independent_audit_local.json")
    budget = read("runs/budget.json")
    assert audit["passed"]
    summary = dict(status="fixed_confirmation_complete", original_consistency_freeze="empty_unchanged",
        training_runs=24, new_checkpoints=24, reused_DEV_checkpoints=18, seeds=[42,1903,2026],
        GPU_seconds=budget["charged_seconds"], GPU_hours=budget["charged_seconds"]/3600,
        fixed_candidate_order=["paired_zero","iid_zero"], no_reselection=True,
        passing_fixed_candidates=[n for n in ["paired_zero","iid_zero"]
                                  if results["candidates"][n]["comparisons"]["bestpure"]["sixfold"]["qualifies"]],
        no_external_teacher_or_pretrained_signal=True, no_official_submission=True,
        results={name:row["comparisons"] for name,row in results["candidates"].items()},
        fixed_seed_diagnostics=read("runs/seed_diagnostics.json"))
    (ROOT/"runs/delivery_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8",newline="\n")
    table = "\n".join(
        f"| {name} | {row['comparisons']['bestpure']['sixfold']['mean_gain_percent']:+.6f}% | "
        f"{row['comparisons']['bestpure']['sixfold']['improved_metrics']}/5 | "
        f"{row['comparisons']['bestpure']['sixfold']['winning_windows']}/6 | "
        f"{row['comparisons']['bestpure']['sixfold']['worst_regression_percent']:.6f}% | "
        f"{row['comparisons']['bestpure']['sixfold']['qualifies']} |"
        for name,row in results["candidates"].items())
    body = f"""# 普通监督 LSTM：固定采样确认实验

24次新训练和24次CUDA重载/未来替换已完成，另复用18份已冻结DEV权重。候选顺序始终为paired主、IID次，没有根据确认集更换配方或参数。

| 候选 | 六折平均误差下降，相对最新纯冠军 | 改善指标均值 | 改善窗口 | 最坏单项退步 | 通过纯升级门槛 |
|---|---:|---:|---:|---:|---|
{table}

这里的百分比只相对纯模型，不是混合模型收益，也不能直接加到用户“相对旧固定混合基准累计达到1%”的目标上。完整DEV、CONF、六折，以及旧pure9/未门控75:25参照，见 `runs/confirmation_results.json`。

## 为什么另开这个实验

上一轮一致性正则失败：最好的实际候选在DEV改善0.093941%，但不加正则的paired控制改善0.095159%。原实验保持空冻结。这一轮在看到该诊断结果后另行登记，把两种普通监督采样作为固定候选，不把收益归因于一致性。原DEV没有重新训练或重新评分。

两候选的原DEV分别改善0.095159%与0.072695%，均五指标均值、2/3窗口改善。paired相对IID仅平均改善0.021626%、2项指标和1/3窗口更好，因此不预先声称成对采样全面优于IID。历史窗口已多次探索，不能称盲测。

相对旧normal成员，本轮普通训练的窗口抽样、随机流及两次forward的损失归约方式共同变化。因此即使IID候选通过，也只能归因到这一固定训练流程，不能单凭结果证明“IID采样”本身优于旧实现，更不称为新网络结构。paired与IID之间才是同期匹配采样对照。

## 训练与预测组成

全部新权重从随机初始化开始，只使用各起点之前的比赛数据。保持旧normal LSTM、原损失、AdamW学习率1e-4/权衰减0.01/梯度裁剪1、100次更新和42/1903/2026种子。paired每批两个相邻起点对（间距12行）；IID每批四个独立窗口。保留原两次梯度计算和同步dropout，辅助梯度系数为0，仅用于匹配计算/RNG流程。

三种子normal预测先等权平均，替换旧75/25纯组合中0.525的normal槽位，再应用已固定的波动门控。门控非线性，所以 `equal_average` 指normal成员先平均；单seed最终组合只作诊断，不把它们再平均替代主输出。没有任何外部预训练模型预测、权重或蒸馏信号。

本轮IID三个单seed组合相对纯冠军的平均变化分别为-0.012229%、-0.056041%、-0.182071%；预先登记的三seed平均才产生正收益。结果支持保留固定集成，不能声称单模型稳定胜出，不能事后挑选种子。完整固定种子敏感性见 `runs/seed_diagnostics.json`。

## 查看与复现

先看 `output/jupyter-notebook/paired-sampling.ipynb`、本README和 `runs/delivery_summary.json`。协议、登记、DEV冻结、全局授权与旧来源SHA在 `protocol.json` 和 `runs/`。新模型在 `runs/models/配方/种子/起点/step0100.pt`；旧18份DEV权重保持在上一轮路径并逐一绑定。`runs/final/配方/normal/`保存独立normal输出，`runs/final/配方/equal_average/`保存组合输出和官方CSV。

```bash
python -B sampling.py train       # 仅在新的复现目录执行；要求有效全局冻结/GPU交接授权
python -B sampling.py audit_cuda  # 24权重重载和未来替换
python -B evaluate.py             # 固定两候选，不重选
python -B audit.py                # Linux严格公式/指标/CSV审计
python -B audit.py --allow-cross-platform-roundoff  # Windows的exp可有少量ULP差
python -B predict_frozen.py --candidate iid_zero --origin 1728 --out replay.npy
```

`predict_frozen.py`仅需NumPy，核对输入SHA并重算组合公式后复放已封存的标准数组/CSV字节；这是缓存回放，不冒充重新运行网络。完整训练还需要同级旧LSTM源码和原始CSV，清单分别列出必需依赖和18个复用DEV权重。不要在封存目录覆盖旧结果。

## 验证与成本

独立审计核对42个normal复制、14个种子均值、56个组合公式、18个分数比较和两份289×218官方CSV。CUDA重载逐位一致；1728没有可篡改的未来训练行，该起点的未来替换是空操作，不能单独当泄漏证明，其余18次确认起点检查实际替换了未来行。

本轮GPU阶段记录 {budget['charged_seconds']:.3f} 秒（{budget['charged_seconds']/3600:.6f}小时）。实际环境记录随交付保存；固定权重重载一致不等于任意硬件重训都逐位一致。比赛没有自动提交，混合主方案取舍由父级报告独立说明。
"""
    (ROOT/"README.md").write_text(body,encoding="utf-8",newline="\n")
    path = ROOT/"output/jupyter-notebook/paired-sampling.ipynb"
    nb = nbformat.read(path,as_version=4)
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    nb.cells = [
        md("# 普通监督 LSTM 采样：固定确认\n\n一致性实验已空冻结，本页检验其普通训练对照。候选/步数/种子在CONF前固定，不按确认结果调参。"),
        code("from pathlib import Path\nimport json, pandas as pd\nroot=Path.cwd()\nread=lambda p: json.loads((root/p).read_text(encoding='utf-8'))\nsummary=read('runs/delivery_summary.json'); results=read('runs/confirmation_results.json')\n{'seeds':summary['seeds'],'new_training_runs':summary['training_runs'],'GPU_hours':summary['GPU_hours']}"),
        md("## 六折结果：三个纯参照分别看\n正值为相对误差下降。没有把纯模型进步记作混合模型进步。"),
        code("rows=[]\nfor name,item in results['candidates'].items():\n    for ref,splits in item['comparisons'].items():\n        rows.append(dict(candidate=name,reference=ref,**{k:v for k,v in splits['sixfold'].items() if k in ['mean_gain_percent','improved_metrics','winning_windows','worst_regression_percent','qualifies']}))\npd.DataFrame(rows)"),
        md("## 开发与确认分开\nDEV来自上一轮诊断，不是新盲测。最终结构、三个种子和训练步数没有被CONF选择。"),
        code("pd.DataFrame([dict(candidate=n,split=split,**{k:v for k,v in d.items() if k in ['mean_gain_percent','improved_metrics','winning_windows','worst_regression_percent','qualifies']}) for n,x in results['candidates'].items() for split,d in x['comparisons']['bestpure'].items()])"),
        md("## 五指标均值取舍\n至少4项改善、总均值下降、多数窗口改善、最坏单项退步不超过2%；容差1e-8。"),
        code("pd.DataFrame({n:x['comparisons']['bestpure']['sixfold']['metric_gain_percent'] for n,x in results['candidates'].items()})"),
        md("## 固定种子敏感性\n三个种子都保留且只等权平均；不能按确认分数挑种子。若单seed均不胜出而平均胜出，应把结果称为集成收益。"),
        code("pd.DataFrame([{k:v for k,v in x.items() if k!='ratios'} for x in read('runs/seed_diagnostics.json')['rows']])"),
        md("## 组成与检查\n先平均normal，再替换0.525槽位并应用固定门控。下列审计从原始预测独立复算，Notebook本身不训练。"),
        code("audit=read('runs/independent_audit_local.json'); cuda=read('runs/audit_cuda.json')\nassert audit['passed'] and cuda['passed'] and cuda['count']==24\n{'counts':audit['counts'],'max_formula_relative':audit['max_relative_formula_difference'],'new_checkpoint_hashes':audit['checkpoint_hashes']}"),
        md("## 官方输出\n两候选各有官方289行预测。是否保留/升级与是否自动提交是不同动作；本实验未自动提交。"),
        code("for candidate in ['paired_zero','iid_zero']:\n    table=pd.read_csv(root/f'runs/final/{candidate}/equal_average/candidate.csv')\n    assert table.shape==(289,218)\n    print(candidate,table.shape,table.timestamp.iloc[0],table.timestamp.iloc[-1])"),
    ]
    nb.metadata.kernelspec=dict(name="python3",display_name="Python 3",language="python")
    NotebookClient(nb, timeout=120,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute()
    nbformat.write(nb,path)
    import hashlib
    (ROOT/"runs/notebook_verification.json").write_text(json.dumps(dict(passed=True,
        code_cells=sum(x.cell_type=="code" for x in nb.cells),
        notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2)+"\n",encoding="utf-8",newline="\n")
    print("DOCUMENTATION_COMPLETE")


if __name__ == "__main__":
    main()
