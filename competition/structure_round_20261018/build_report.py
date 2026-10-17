"""CPU-only notebook reading frozen experiment records, with small teaching examples."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output/jupyter-notebook/structure-review.ipynb'

def main():
    b=nbf.read(OUT,as_version=4);md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    b.cells=[
        md('# 季节差分、表格基础模型与纯 LSTM 训练\n\n'
           '面向已了解基础 Python/NumPy 与 LSTM 的课程同学；读完可区分权重平均、预测平均、因果季节还原，以及开发收益和后续检验。\n\n'
           '至少四项平均指标改善、总体误差下降、多数窗口改善；五项改善优先。固定目标保持不变，每轮新增收益不累加百分数。'
           '所有历史窗口已反复曝光且互有重叠，只能称为探索性回测。这个 Notebook 只读固定结果，不训练模型、不执行比赛提交。'),
        code("from pathlib import Path\nimport json\nimport numpy as np\nimport pandas as pd\n"
             "parents=[Path.cwd(),*Path.cwd().parents]\n"
             "P=next((p for p in parents if (p/'foundation_gate_20261018').is_dir()),None)\n"
             "if P is None: P=next(p/'competition' for p in parents if (p/'competition/foundation_gate_20261018').is_dir())\n"
             "def read(name): return json.loads((P/name).read_text(encoding='utf-8'))\n"
             "summary=read('structure_round_20261018/round_summary.json')\n"
             "print('状态:',summary['status'])\nprint('本轮达到1%:',summary['one_percent_met'])\n"
             "print('默认候选是否改变:',summary['default_changed'])"),
        md('## 1. 同一网络，改变训练更新方式\n\n'
           'SAM 先沿当前梯度移动一小步，再在移动位置计算梯度，最后用该梯度更新原始权重。直觉上，它试图避免只在一个很窄的位置损失低。'
           '扰动是 `e = rho * g / (||g|| + epsilon)`。本实验只试 rho=0.02、0.05，保持数据、初始化和 dropout 相同。'
           '这不是对更平坦或更好泛化的证明。\n\n'
           'EMA 用 0.98 的历史权重递推；算术平均从第50步开始每10步采样。后者没有复制原 SWA 论文的 SGD 与周期学习率方案，称为轨迹权重平均更准确。'
           '两个普通 AdamW 更新的控制与 SAM 使用相同前反向次数，帮助区分算法收益与额外计算收益。'),
        code("pure=read('lstm_flatness_20261018/runs/all_dev_results.json')\n"
             "assert read('structure_round_20261018/pure_independent_audit.json')['passed']\n"
             "rows=[]\nfor r in pure:\n"
             "    x=r['comparisons']['bestpure']\n"
             "    rows.append({'方案':r['id'],'仅诊断':r['diagnostic_only'],'相对最佳纯模型下降%':x['mean_gain_percent'],'改善指标':x['improved_metrics'],'相同更新控制下降%':r['comparisons']['matched_same_updates']['mean_gain_percent'],'双计算控制下降%':r['comparisons']['adamw_two_pass_diagnostic']['mean_gain_percent']})\n"
             "display(pd.DataFrame(rows).sort_values('相对最佳纯模型下降%',ascending=False).head(12).round(5))\n"
             "print('冻结:',[r['id'] for r in read('lstm_flatness_20261018/runs/frozen.json')['candidates']])"),
        md('### 匹配种子数量，检验组合是否降低波动\n\n'
           '单种子新模型与多模型旧组合的比较可能受到随机种子波动影响。因此在看过单种子开发结果后另立实验：'
           '只固定 SAM05＋SWA600 的三种子预测平均，并配置同三种子的普通 AdamW 控制。'
           '42种子复用旧训练，1903和2026重新从随机权重训练。平均的是预测，不是不同随机初始化的参数。'
           '这项后续检验不撤销旧空冻结；三种子的波动也只能作描述，不能宣称统计显著。'),
        code("seeds=read('lstm_flatness_seeds_20261018/runs/all_dev_results.json')\n"
             "assert read('structure_round_20261018/seed_average_independent_audit.json')['passed']\n"
             "display(pd.DataFrame([{'角色':r['role'],'相对最佳纯组合下降%':r['comparisons']['bestpure']['mean_gain_percent'],'改善指标':r['comparisons']['bestpure']['improved_metrics'],'相对同recipe种子42下降%':r['comparisons']['same_recipe_seed42']['mean_gain_percent'],'相对三种子普通控制下降%':r['comparisons']['matched_three_seed_control']['mean_gain_percent']} for r in seeds]).round(6))\n"
             "print('三种子冻结:',[r['id'] for r in read('lstm_flatness_seeds_20261018/runs/frozen.json')['candidates']])"),
        md('## 2. 预测流量变化，而不是流量水平\n\n'
           'Toto 输入改为 `d[t]=y[t]-y[t-288]`，预测后加回前一天。同样比较 log1p 比率与 asinh 差分；只使用固定中位数。'
           '第289步的前一天已经进入预测区间，因此基值必须取预测第1步。它是递推点近似，不能声称是两个随机量之和的精确中位数。'
           '例如前一天为100，预测第1步变化为10、最后一步变化为20，则第1步为110、最后一步为130。'),
        code("last_day=np.full((288,1),100.)\nchange=np.zeros((289,1));change[0]=10.;change[288]=20.\n"
             "prediction=np.zeros_like(change)\nfor h in range(289):\n"
             "    base=last_day[h] if h<288 else prediction[0]\n"
             "    prediction[h]=np.maximum(base+change[h],0)\n"
             "assert prediction[0,0]==110 and prediction[288,0]==130\n"
             "print('第1步:',prediction[0,0],'第289步:',prediction[288,0])"),
        code("diff=read('foundation_difference_20261018/runs/development.json')\n"
             "assert read('foundation_difference_20261018/runs/independent_audit.json')['passed']\n"
             "display(pd.DataFrame([{'方案':r['name'],'相对发布下降%':r['published']['mean_gain_percent'],'改善指标':r['published']['metric_wins'],'开发合格':r['eligible_for_freeze']} for r in diff['candidates']]).sort_values('相对发布下降%',ascending=False).head(10).round(6))\n"
             "print('冻结:',[r['name'] for r in read('foundation_difference_20261018/runs/frozen.json')['selected']])"),
        md('## 3. 把时间预测转成表格回归\n\n'
           'TabICLv2 用序号、已知日期时间、从历史前缀提取的周期特征预测每个小区。未来289行的目标值全部缺失，只有合法时间特征可见。'
           '四个配置是原值/log1p × 最近576点/完整前缀，各自配同特征的 LightGBM-L1。'
           '如果树模型获胜，收益归于该时间特征回归方法，不能宣传为 TabICL 的贡献。权重固定、本地推理、不微调。'),
        code("tab=read('foundation_tabicl_20261018/runs/development.json')\n"
             "display(pd.DataFrame([{'方案':r['name'],'相对发布下降%':r['published']['mean_gain_percent'],'改善指标':r['published']['metric_wins'],'开发合格':r['eligible_for_freeze']} for r in tab['candidates']]).sort_values('相对发布下降%',ascending=False).head(12).round(6))\n"
             "print('冻结:',[r['name'] for r in read('foundation_tabicl_20261018/runs/frozen.json')['selected']])"),
        md('## 4. 四项实际改善与优化器额外保护线\n\n'
           '严格差分试验要求保护项各改善0.01%，返回的一个未收敛提案虽然实际四项微升，却未达到该额外保护线。'
           '用户没有要求每项至少提高0.01%。因此另立 difference_actual_four 目录冻结这唯一有限配方，并做一次历史检验。'
           '不修改原失败记录，不重新拟合，也不声称该配方是优化器收敛解或最优解。开发提升仅0.010422%，不能直接外推为六折收益。'
           'TabICL 分支也用同样规则另行保存一个实际五项改善的树模型提案；它与原两项冻结配方共享同一专家预测，只改变已固定的混合系数。'),
        md('## 5. 冻结后的历史检验与保留结论\n\n'
           '开发不合格的分支不继续读取后续区间。合格时先保存最多两个配方，再按冻结顺序检验；不根据后续成绩重新排序或追加参数。'
           '表中正数表示平均相对误差下降。即使表中数字较大，仍需同时通过改善指标数量、改善窗口数量与单项退步限制。'),
        code("rows=[]\nfor folder in ['foundation_difference_20261018','foundation_tabicl_20261018','difference_actual_four_20261018','tabicl_actual_four_20261018']:\n"
             "    path=P/folder/'runs/confirmation.json'\n"
             "    if path.exists():\n"
             "        for r in json.loads(path.read_text(encoding='utf-8'))['candidates']:\n"
             "            x=r['published']['all'];t=r['target']['all']\n"
             "            rows.append({'方案':r['name'],'相对固定目标下降%':t['mean_gain_percent'],'相对发布下降%':x['mean_gain_percent'],'改善指标':x['metric_wins'],'改善区间':x['fold_wins'],'可升级':r['qualifies_upgrade']})\n"
             "if rows: display(pd.DataFrame(rows).round(6))\nelse: print('新融合分支未通过开发筛选，无后续检验。')\n"
             "print('当前推荐:',summary['recommended_candidate'])\nprint('稳定版对固定目标下降%:',summary['stable']['all']['mean_gain_percent'])"),
        md('### 小练习：四项改善是否足够？\n\n'
           '假设五项平均误差比分别为 `[0.999,0.998,0.997,0.999,1.001]`。先判断改善项数与整体变化，再运行下面的参考计算。'
           '这只能检查两个平均条件；仍缺逐窗口结果，不能直接判定方案合格。可修改第五项为1.02，观察平均结果如何变化。'),
        code("example_ratios=np.array([0.999,0.998,0.997,0.999,1.001])\n"
             "print('改善指标:',int((example_ratios<1-1e-8).sum()))\n"
             "print('平均相对误差下降%:',100*(1-example_ratios.mean()))\n"
             "print('完整资格还需要多数窗口改善及最大退步检查。')"),
        md('## 阅读与复现\n\n'
           '先看各分支 README、protocol、冻结结果，再运行独立审计。GitHub 的 latest 资源包用于重现已保留预测，history 包用于恢复全部研究权重与预测缓存。'
           '预训练权重按固定版本另外下载；这些历史回测不能替代官方隐藏测试。\n\n'
           '来源：[SAM](https://arxiv.org/abs/2010.01412)、[SWA](https://arxiv.org/abs/1803.05407)、'
           '[季节差分](https://otexts.com/fpp3/arima.html#seasonal-differencing)、'
           '[Toto](https://github.com/DataDog/toto/blob/main/toto2/README.md)、[TabICL](https://github.com/soda-inria/tabicl)。')
    ]
    b.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
    nbf.write(b,OUT);NotebookClient(b,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute();nbf.write(b,OUT)
    print('NOTEBOOK_EXECUTED',sum(c.cell_type=='code' for c in b.cells),str(OUT))

if __name__=='__main__':main()
