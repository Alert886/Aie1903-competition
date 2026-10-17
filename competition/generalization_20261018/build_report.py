"""Build a small CPU-only report from frozen experiment evidence."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output/jupyter-notebook/generalization-review.ipynb'

def build():
    notebook=nbf.read(OUT,as_version=4)
    md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
    notebook.cells=[
        md('# 泛化诊断与新基础预测模型\n\n'
           '目标：在固定原目标的五指标平均相对误差上争取再下降1%，同时检查对已发布版本是否有增益。'
           '接受至少四项平均指标改善、整体平均下降、多数区间改善，第五项允许有限退步；五项均改善仅为优先条件。'
           '**所有历史窗口已经曝光且部分重叠，本轮不是独立盲测。** 本文只读冻结结果，不启动GPU或提交比赛。'),
        code("from pathlib import Path\nimport json\nimport numpy as np\nimport pandas as pd\n"
             "np.random.seed(42)\nparents=[Path.cwd(),*Path.cwd().parents]\n"
             "PROJECT=next((p for p in parents if (p/'foundation_gate_20261018').is_dir()),None)\n"
             "if PROJECT is None:\n    PROJECT=next(p/'competition' for p in parents if (p/'competition/foundation_gate_20261018').is_dir())\n"
             "def read(path):\n    return json.loads((PROJECT/path).read_text(encoding='utf-8'))\n"
             "METRICS=['MAE','RMSE','MAPE','M3','M6']\n"
             "print('DEV:720/864/1008；后续历史检查:576/1152/1439；正式起点:1728')"),
        md('## t0-gamma：添加模型之前先检查互补\n\n'
           '固定576点上下文，比较单变量/217小区联合预测、有/无已知日内时间特征，共四个设置。'
           '用其中位预测q修正已发布预测g：`g+w*g/(g+1e6)*(q-g)+cal*g`。'
           '只在开发区间拟合两个系数，与只做校准的控制组比较。这里的模型参数没有重新训练。'),
        code("t0=read('foundation_t0_20261018/delivery_summary.json')\n"
             "assert read('generalization_20261018/t0_independent_audit.json')['passed']\n"
             "rows=[]\nfor name,r in t0['native_DEV_relative_published'].items():\n    rows.append({'输入':name,**r['metric_gain_percent']})\n"
             "display(pd.DataFrame(rows).set_index('输入').round(4))\n"
             "print('冻结候选:',t0['selected'],'；进入后续检查:',t0['CONF_run'])"),
        md('上表正数表示误差下降。原生模型的某一项更好，不代表加入少量权重后就能让至少四项改善。'
           '同一输入的CUDA数值变化已在评分前统一修复：确定性计算、MATH注意力路径、固定随机种子。'
           '之后四配置的未来数据突变和权重重载均逐位一致。原语法快照保留，正式分析入口为`fit_t0_fixed.py`。'),
        code("r=t0['nonzero_ineligible_candidate']['published']\n"
             "display(pd.DataFrame([{'候选':'唯一非零t0权重','相对已发布平均下降%':r['mean_gain_percent'],**r['metric_gain_percent'],'改善指标数':r['metric_wins']}]).round(6))\n"
             "assert r['metric_wins']<4\nprint('未达到四项门槛，不能替换默认模型。')"),
        md('## 纯 LSTM：训练损失降低不等于预测更好\n\n'
           '从自己用本比赛数据训练的100步检查点继续训练，比较全部参数、仅预测MLP、仅最后线性层。'
           '所有分支重置AdamW，使用相同批次与dropout随机流，固定额外100/300/500步。'
           '冻结参数是为了检验继续训练是否破坏已有表示；这是假设检验，不能把相关性直接称为因果证明。'),
        code("pure=read('lstm_generalization_20261018/runs/all_dev_results.json')\n"
             "assert read('generalization_20261018/pure_independent_audit.json')['passed']\n"
             "rows=[]\nfor row in pure:\n    r=row['vs_pure9']\n    rows.append({'配置':row['id'],'相对pure9平均下降%':r['mean_gain_percent'],'改善指标数':r['improved_metrics'],'改善区间数':r['winning_windows'],'最差单项退步%':r['worst_metric_regression_percent']})\n"
             "display(pd.DataFrame(rows).sort_values('相对pure9平均下降%',ascending=False).round(5))\n"
             "print('冻结候选:',[r['id'] for r in read('lstm_generalization_20261018/runs/frozen.json')['candidates']])"),
        md('比较参照必须分清：受限训练可以明显胜过已经退步的全参数续训，但仍可能输给已有最佳纯模型。'
           '下面同时列出这两种参照，避免只报告较大的一个百分比。pure9是纯模型参考，不是已发布融合。'),
        code("rows=[]\nfor row in pure:\n    if row['extra_step']==500 and row['mode']!='full':\n        rows.append({'配置':row['id'],'相对匹配全参数续训下降%':row['vs_full_reset']['mean_gain_percent'],'相对pure9下降%':row['vs_pure9']['mean_gain_percent'],'相对原100步下降%':row['vs_unchanged100']['mean_gain_percent']})\n"
             "display(pd.DataFrame(rows).round(5))"),
        md('## Sundial：采样输出与点预测选择\n\n'
           '固定三个随机种子，每种子128条预测，共384条；在原流量空间先将每条样本投影为非负值，'
           '再分别取均值、中位数。log输入先逐样本用`expm1`恢复流量，不能用`expm1(平均log)`冒充流量均值。'
           '四种输入为288/576历史长度×原值/log1p。样本数和随机种子固定，不选最好的一次随机采样。'),
        code("example=np.array([1.,3.,30.])\n"
             "display(pd.DataFrame({'原流量样本':example,'log1p样本':np.log1p(example)}))\n"
             "print('流量均值',example.mean(),'流量中位数',np.median(example),'先平均log再逆变换',np.expm1(np.log1p(example).mean()))\n"
             "path=PROJECT/'foundation_sundial_20261018/runs/frozen.json'\n"
             "if path.exists():\n    f=json.loads(path.read_text(encoding='utf-8'))\n    print('Sundial开发冻结:',[r['name'] for r in f['selected']])\nelse:\n    print('Sundial尚未完成开发冻结，不报告预测收益。')"),
        code("sundial_path=PROJECT/'foundation_sundial_20261018/runs/development.json'\n"
             "if sundial_path.exists() and path.exists():\n"
             "    dev=json.loads(sundial_path.read_text(encoding='utf-8'))\n"
             "    rows=[]\n"
             "    for r in dev['candidates']:\n"
             "        z=r['published']\n"
             "        rows.append({'候选':r['name'],'开发相对已发布下降%':z['mean_gain_percent'],**z['metric_gain_percent'],'改善指标数':z['metric_wins'],'通过冻结门槛':r['eligible_for_freeze']})\n"
             "    display(pd.DataFrame(rows).sort_values('开发相对已发布下降%',ascending=False).head(8).round(6))\n"
             "    audit=read('generalization_20261018/sundial_independent_audit.json')\n"
             "    assert audit['passed']\n"
             "    print('原生预测相对已发布融合，正数为误差下降：')\n"
             "    display(pd.DataFrame([{'原生专家':r['name'],'开发平均下降%':r['mean_gain_percent'],**r['metric_gain_percent']} for r in audit['native_development_vs_published']]).round(4))\n"
             "    print('独立重算采样组合数:',len(audit['sample_aggregation']),'；拟合数:',len(audit['development']))\n"
             "    cp=PROJECT/'foundation_sundial_20261018/runs/confirmation.json'\n"
             "    if cp.exists():\n"
             "        cr=json.loads(cp.read_text(encoding='utf-8'))\n"
             "        display(pd.DataFrame([{'候选':r['name'],'参照':ref,'六折平均下降%':r[ref]['all']['mean_gain_percent'],**r[ref]['all']['metric_gain_percent']} for r in cr['candidates'] for ref in ['target','published']]).round(6))\n"
             "    else:\n"
             "        print('没有进入后续历史检查，不能把开发成绩称为六折收益。')\n"
             "else:\n"
             "    print('Sundial仍在执行，本表暂不展示成绩。')"),
        md('## 结果适用范围\n\n'
           'DEV选型后冻结，只有合格候选才进入后续历史检查。空冻结意味着这一有限矩阵未找到升级，'
           '不证明整个模型家族无效。反复查看这些历史数据会增加选型过拟合风险，最终泛化仍由官方隐藏集检验。'
           '详细独立数组与哈希核对见本目录`audit_t0.py`、`audit_pure.py`及相应JSON。\n\n'
           '来源：[t0官方实现](https://github.com/theforecastingcompany/tfc-t0)、'
           '[特征失真假设论文](https://arxiv.org/abs/2202.10054)、'
           '[Sundial官方实现](https://github.com/thuml/Sundial)。这些资料提供机制与实现来源，不代表本项目复现了论文榜单。'),
    ]
    notebook.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
    nbf.write(notebook,OUT)
    NotebookClient(notebook,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbf.write(notebook,OUT)
    print('EXECUTED_REPORT',sum(c.cell_type=='code' for c in notebook.cells),str(OUT))

if __name__=='__main__':build()
