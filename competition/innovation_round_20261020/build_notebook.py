"""Build and execute a short teaching notebook from the immutable audit."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient

R = Path(__file__).resolve().parent


def main():
    cells = [
        nb.v4.new_markdown_cell(
            "# 从机制假设到可复现实验\n\n"
            "本轮目标：相对旧固定基准，六个历史区间的五项误差比值平均下降至少 1%。"
            "同时相对本轮起点至少四项均值改善、多数区间改善、单折单项退步不超过 2%。"
            "这些区间重叠且已反复用于研究，因此不能把结果解释为独立泛化保证。"),
        nb.v4.new_code_cell(
            "from pathlib import Path\nimport json, sys\nimport numpy as np\nimport pandas as pd\n"
            "R = Path.cwd()\nassert (R/'final_audit.json').exists()\n"
            "audit = json.loads((R/'final_audit.json').read_text(encoding='utf-8'))\n"
            "assert audit['passed']\n"
            "print('Python', sys.version.split()[0], 'NumPy', np.__version__, 'pandas', pd.__version__)\n"
            "print('累计1%目标:', audit['cumulative_goal_met'])"),
        nb.v4.new_markdown_cell(
            "## 比较口径\n\n"
            "对每个区间、每个指标计算 `新误差/基准误差`，再平均 30 个比值。"
            "改善百分比为 `100×(1−平均比值)`；不能把不同阶段四舍五入后的百分数直接相加。"
            "下表列出冻结候选，不按确认分数重新排列或调参。"),
        nb.v4.new_code_cell(
            "rows = []\nfor r in audit['rows']:\n"
            "    c, t = r['current']['all'], r['target']['all']\n"
            "    rows.append({'候选':r['name'],'对本轮起点改善%':c['mean_gain_percent'],"
            "'对旧基准累计改善%':t['mean_gain_percent'],'本轮改善指标':c['metric_wins'],"
            "'本轮改善区间':c['fold_wins'],'保留资格':r['qualifies_upgrade']})\n"
            "pd.DataFrame(rows)"),
        nb.v4.new_markdown_cell(
            "## 机制与对照\n\n"
            "随机分组平均让模型在不同的小区交互集合上预测，平均后取相对于联合推理的差值；"
            "有界差分避免直接用较弱的完整模型替换强基准。PIT 分布校准则利用已经兑现的历史误差，"
            "调整分位概率并采用 MAPE 对应的加权中位数决策。\n\n"
            "失败对照同样重要：Ward 聚类未通过筛选；相邻起点一致性损失未胜过匹配的普通 LSTM；"
            "纯 LSTM 的小幅改善未能直接转移到融合。这些结果限定了可以合理声称的创新。"),
        nb.v4.new_code_cell(
            "chosen = audit['selected']\n"
            "assert chosen is not None\n"
            "metric_table = pd.DataFrame({"
            "'相对本轮起点改善%':chosen['current']['all']['metric_gain_percent'],"
            "'相对旧基准改善%':chosen['target']['all']['metric_gain_percent']})\n"
            "display(metric_table)\n"
            "ratios = np.array(chosen['target']['all']['ratios'])\n"
            "assert abs(100*(1-ratios.mean())-chosen['target']['all']['mean_gain_percent']) < 1e-12\n"
            "pd.DataFrame({'预测起点':[f['origin'] for f in chosen['target']['all']['folds']],"
            "'相对旧基准改善%':100*(1-ratios.mean(1))})"),
        nb.v4.new_markdown_cell(
            "## 不评分的结果重放\n\n"
            "下面只读取已保存、哈希绑定的原生模型输出并重放冻结公式，不重新选择系数，"
            "也不访问验证标签。这样队友无需 GPU 就能确认交付结果一致。"
            "完整原生推理和 LSTM 训练另见各分支 README。"),
        nb.v4.new_code_cell(
            "sys.path.insert(0, str(R))\nimport predict_frozen\n"
            "manifest = json.loads((R/'replay_manifest.json').read_text(encoding='utf-8'))\n"
            "for origin in manifest['origins']:\n"
            "    p = predict_frozen.replay(manifest, int(origin))\n"
            "    assert p.shape == (289,217) and np.isfinite(p).all() and (p>=0).all()\n"
            "print('七个起点逐位重放通过；正式候选为289行、217列预测。')"),
    ]
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    client = NotebookClient(notebook, timeout=60, kernel_name="python3",
                            resources={"metadata": {"path": str(R)}})
    client.execute()
    out = R / "innovation_results.ipynb"
    assert not out.exists()
    nb.write(notebook, out)
    print("NOTEBOOK_EXECUTED", out)


if __name__ == "__main__":
    main()
