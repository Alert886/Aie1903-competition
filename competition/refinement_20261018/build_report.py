"""Build and execute the small CPU-only companion to this refinement round."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'output/jupyter-notebook/refinement-review.ipynb'


def build():
    notebook = nbf.read(OUT, as_version=4)
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    notebook.cells = [
        md('# 发布后优化：纯 LSTM 改进与融合取舍\n\n'
           '问题：相对固定的原目标底座，能否让五项平均相对误差再下降至少1%，并保留至少四项均值改善、多数区间改善？'
           '另将已发布的 Toto 流量门控作为稳定参照，避免只看综合平均而隐藏指标交换。\n\n'
           '**这些历史区间已反复使用且重叠，不是独立盲测。** 本 Notebook 复算已保存的报告，不启动训练、不提交比赛。'),
        code("from pathlib import Path\nimport json\nimport hashlib\nimport numpy as np\nimport pandas as pd\n"
             "np.random.seed(42)\n"
             "parents = [Path.cwd(), *Path.cwd().parents]\n"
             "PROJECT = next((p for p in parents if (p/'foundation_gate_20261018').is_dir()), None)\n"
             "if PROJECT is None:\n    PROJECT = next(p/'competition' for p in parents if (p/'competition/foundation_gate_20261018').is_dir())\n"
             "def read(path):\n    return json.loads((PROJECT/path).read_text(encoding='utf-8'))\n"
             "METRICS = ['MAE','RMSE','MAPE','M3','M6']\n"
             "DEV, CONF = [720,864,1008], [576,1152,1439]\n"
             "print('固定原目标：accuracy_seed_next objective_equal_average；DEV', DEV, '后续检查', CONF)"),
        md('## 试验顺序和边界\n\n'
           '先审计旧选型规则的浮点边界；再比较固定权重与使用 Toto 预测区间宽度的条件权重；'
           '纯模型独立检查多种子预测的互补，并开展折内遮挡重建预训练；最后检查纯分支改进能否迁移到已发布融合。'
           '每个子试验仅用 DEV 冻结有限候选，之后记录其余历史区间的结果。后续试验已经受前轮结果启发，必须计入反复探索。'),
        code("published = read('innovation_20261018/round_summary.json')\n"
             "precision = read('selector_precision_20261018/evaluation.json')\n"
             "fusion = read('fusion_refine_20261018/runs/confirmation.json')\n"
             "records = [{'方法':'已发布 Toto 门控','平均下降%':published['six_fold_gain_percent'], **published['metrics'], '改善区间':published['fold_wins']}]\n"
             "def append_result(name, report):\n    records.append({'方法':name,'平均下降%':report['mean_gain_percent'], **report['metric_gain_percent'],'改善区间':report['fold_wins']})\n"
             "append_result('选型数值审计',precision['all'])\n"
             "for row in fusion['candidates']:\n    append_result(row['name'],row['target']['all'])\n"
             "pd.DataFrame(records).set_index('方法').round(6)"),
        md('正数表示误差下降。上表都相对同一个原目标底座。下面改用**已发布版本**作参照，'
           '可以看到更高的综合降幅是否伴随其他指标退步。两张表的百分比不能相加。'),
        code("relative = []\n"
             "for row in fusion['candidates']:\n    r=row['published']['all']\n    relative.append({'方法':row['name'],'平均下降%':r['mean_gain_percent'],**r['metric_gain_percent'],'改善指标数':r['metric_wins']})\n"
             "pd.DataFrame(relative).set_index('方法').round(6)"),
        md('## 机制：区间宽度并不自动等于可靠性\n\n'
           '用 Toto 的10%与90%分位数之差表示区间宽度，构造一个有界特征：'
           '`r=(2*中位数+1)/(2*中位数+区间宽度+1)`。然后学习 `w1*r+w2*(1-r)`。'
           '这不是已校准的置信概率；要与固定权重作匹配对照，才能判断该特征是否有额外价值。'
           '两个条件权重相等时，预测和正则项都能精确恢复固定权重模型。'),
        code("q = 200_000.0\nwidth = np.array([20_000,100_000,400_000,1_000_000],dtype=float)\n"
             "r=(2*q+1)/(2*q+width+1)\n"
             "pd.DataFrame({'示意区间宽度':width,'precision特征r':r,'等权时有效权重':.4*r+.4*(1-r)})"),
        md('## 纯模型：预测组合与新训练方式分开记账\n\n'
           '已有纯模型预测的组合不会改变任何网络权重，因此应称为纯模型内部组合。'
           '遮挡重建预训练才是新的训练实验：LSTM从随机权重出发，利用每折可见历史学习重建，'
           '再用预测损失微调；不读取外部模型权重或教师预测。监督控制需匹配总更新数。'),
        code("cache_path=PROJECT/'lstm_refine_20261018/runs/cache_confirmation.json'\n"
             "if cache_path.exists():\n    cf=json.loads(cache_path.read_text(encoding='utf-8'))\n    cr=[]\n    for row in cf:\n        r=row['comparisons']['pure9']\n        cr.append({'纯组合':row['id'],'相对pure9平均下降%':r['mean_gain_percent'],**r['mean_metric_gain_percent'],'改善区间':r['winning_windows']})\n    display(pd.DataFrame(cr).round(6))\n"
             "else:\n    print('纯组合尚未完成冻结后检查。')\n"
             "ssl=read('lstm_refine_20261018/runs/ssl_confirmation.json')\n"
             "sr=[]\n"
             "for row in ssl:\n    if row['seed']=='equal_average':\n        for ref in ['pure9','same_forecast_steps','same_total_updates']:\n            r=row['comparisons'][ref]\n            sr.append({'新训练':row['name'],'参照':ref,'平均下降%':r['mean_gain_percent'],**r['mean_metric_gain_percent'],'改善区间':r['winning_windows']})\n"
             "display(pd.DataFrame(sr).round(6))\n"
             "assert read('refinement_20261018/pure_independent_audit.json')['passed']\n"
             "dr=read('lstm_refine_20261018/runs/ssl_all_dev_results.json')\n"
             "display(pd.DataFrame([{'配置':r['config']['name'],'微调步数':r['forecast_steps'],'DEV相对pure9下降%':r['mean_gain_percent']} for r in dr if r['config']['name'] in ['normal_supervised','point_pretrain600']]).round(6))"),
        md('## 两条分支能否互补\n\n'
           '令 `g` 为已发布融合，`old`、`new`为纯模型的旧、新预测。只迁移纯模型的变化量，'
           '比较绝对修正 `new-old` 与相对修正 `g*(new-old)/(old+1)`；把修正限制在 `±0.5*g`，'
           '再用 DEV 冻结修正强度和微小校准。两条输入相同时修正必须为零，整个计算不读取未来真值。'),
        code("path=PROJECT/'branch_transfer_20261018/runs/confirmation.json'\n"
             "if path.exists():\n    br=json.loads(path.read_text(encoding='utf-8'))\n    rows=[]\n    for row in br.get('candidates',[]):\n        for ref in ['target','published']:\n            r=row[ref]['all']\n            rows.append({'候选':row['name'],'参照':ref,'平均下降%':r['mean_gain_percent'],**r['metric_gain_percent']})\n    display(pd.DataFrame(rows).round(6))\n"
             "else:\n    frozen_path=PROJECT/'branch_transfer_20261018/runs/frozen.json'\n    if frozen_path.exists() and not json.loads(frozen_path.read_text(encoding='utf-8')).get('selected'):\n        print('DEV已冻结空候选：纯分支修正未满足融合四指标改善门槛，因此没有继续看CONF。')\n    else:\n        print('分支迁移尚未完成后续检查，不能据此更新默认候选。')"),
        md('## 分位数决策与模型规模\n\n'
           '另一次有限试验将Toto的30%、50%、70%分位数用非负权重组合。'
           '它没有通过DEV上的四指标改善门槛，未继续读取后续区间来选模型。'
           '规模对照仅把Toto2.0从1B换成2.5B，保持原始流量、217个小区联合输入、576点历史、FP32与随机种子相同。'
           '先看原生预测是否变好，再看它是否能补充现有融合；这两个问题不能混为一谈。'),
        code("quant=read('quantile_decision_20261018/runs/frozen.json')\n"
             "print('分位数试验冻结候选数：',len(quant['selected']))\n"
             "scale=read('foundation_toto_scale_20261018/runs/independent_audit.json')\n"
             "assert scale['passed']\n"
             "display(pd.DataFrame([{'起点':r['origin'],**r['improvement_percent']} for r in scale['native_DEV_scale_comparison']]).round(6))\n"
             "scale_frozen=read('foundation_toto_scale_20261018/runs/frozen.json')\n"
             "print('规模试验冻结候选：',[r['name'] for r in scale_frozen['selected']])\n"
             "if scale_frozen['selected']:\n    sc=read('foundation_toto_scale_20261018/runs/confirmation.json')\n    sr=[]\n    for row in sc['candidates']:\n        for ref in ['target','published']:\n            r=row[ref]['all']\n            sr.append({'候选':row['name'],'参照':ref,'平均下降%':r['mean_gain_percent'],**r['metric_gain_percent'],'改善区间':r['fold_wins']})\n    display(pd.DataFrame(sr).round(6))\n"
             "else:\n    print('规模试验没有合格DEV候选，按协议停止，默认版本保持。')"),
        md('## 复核和判断\n\n'
           '五项误差比值先在各折计算，再取平均；不能混用自然日分数，也不能把多轮提升直接相加。'
           '下面确认保存的百分比与折内比值一致。更完整的独立数组、公式和CSV检查见同目录审计脚本及JSON。'),
        code("for row in fusion['candidates']:\n    for ref in ['target','published']:\n        saved=row[ref]['all']\n        ratios=np.asarray([f['ratios'] for f in saved['folds']])\n        assert abs(100*(1-ratios.mean())-saved['mean_gain_percent'])<1e-10\n"
             "audit=read('refinement_20261018/fusion_independent_audit.json')\nassert audit['passed']\n"
             "print('逐折汇总核对通过；独立五指标、公式、输入哈希与官方CSV审计通过。')"),
        md('## 阅读与复现入口\n\n'
           '先读 `refinement_20261018/README.md` 与各子目录协议、冻结文件和独立审计。'
           '重放候选使用相应 `predict_frozen.py`，从原始数据重新训练则按各子目录说明建立环境。'
           '完整历史资源可以通过仓库下载脚本的 `--profile history` 获取。\n\n'
           '文献：[预测组合综述](https://arxiv.org/abs/2205.04216)、'
           '[特征驱动的组合权重](https://arxiv.org/abs/2108.02082)、'
           '[PatchTST遮挡重建思路](https://arxiv.org/abs/2211.14730)、'
           '[Toto2.0 2.5B官方模型](https://huggingface.co/Datadog/Toto-2.0-2.5B)。本项目借鉴思路，不声称复现这些论文或发明标准LSTM。'),
    ]
    notebook.metadata.kernelspec = dict(display_name='Python 3', language='python', name='python3')
    nbf.write(notebook, OUT)
    NotebookClient(notebook, timeout=180, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
    nbf.write(notebook, OUT)
    print(OUT)
    print('Executed code cells:', sum(c.cell_type == 'code' for c in notebook.cells))


if __name__ == '__main__':
    build()
