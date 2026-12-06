"""Build and execute the compact review notebook from saved experimental evidence."""
from pathlib import Path
import json
import nbformat as nbf
from nbclient import NotebookClient
import joint
ROOT=joint.ROOT
def main():
    root=ROOT/'output/jupyter-notebook/open-models-review.ipynb';nb=nbf.read(root,as_version=4)
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    nb.cells=[
      md('# 四个开源预测模型家族：互补融合与历史复核\n\n**对象**：217小区、289步；本轮基准为 `objective_equal_average`。不把模型排行榜当作本题成绩。≥4项平均改善、整体平均下降、多数历史区间改善、单区间单指标最多退步2%。所有历史区间都已反复使用，不能称为盲测。'),
      code("from pathlib import Path\nimport sys,json,numpy as np,pandas as pd\nnp.random.seed(42)\nROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'joint_protocol.json').exists())\nsys.path.insert(0,str(ROOT))\nimport joint\nc=joint.c\nfrozen=joint.frozen()\nprint('协议、源码、训练数据、基准与全部DEV预测哈希通过')"),
      md('## 先看来源与单独表现\n\nTiRex-2为xLSTM；Toto-2为时间/变量联合建模；Moirai-2提供不同预训练的递归分位数；Granite采用Conformer。下表每家只展示DEV最佳单专家，**负数表示比强融合基准更差**。单独更差仍可能在混合中互补。'),
      code("standalone=json.loads((ROOT/'joint/standalone_development.json').read_text(encoding='utf-8'))\nrows=[]\nfor family in joint.FAMILIES:\n    b=max([r for r in standalone if r['expert']['family']==family],key=lambda r:r['report']['mean_gain_percent'])\n    rows.append({'family':family,'expert':b['expert']['name'],'DEV平均误差下降%':b['report']['mean_gain_percent'],'改善指标数':b['report']['metric_wins']})\ndisplay(pd.DataFrame(rows).round(6))"),
      md('## 有限选择与固定权重\n\n每家最多两个代表，只基于DEV选。非负新模型权重总和≤0.6，校准±1%；两种正则、六组均值约束，共12个联合拟合，并有匹配校准control。没有按CONF反复调权。小于1e-12的权重是数值误差规模，数学复算仍保留。'),
      code("weights=pd.DataFrame({'expert':[e['name'] for e in frozen['experts']],**{f'candidate_{i}':r['coefficients'][:-1] for i,r in enumerate(frozen['selected'])}})\ndisplay(weights)\nprint('calibration',[r['coefficients'][-1] for r in frozen['selected']])"),
      md('## 冻结后的六折复核\n\n计算先对每折每指标除以基准，再平均所有比值。不能把历轮收益相加，也不能只挑好看的区间。'),
      code("decision=json.loads((ROOT/'delivery_selection.json').read_text(encoding='utf-8'))\ndisplay(pd.read_csv(ROOT/'comparison.csv').round(6))\nprint('保留原基准:',decision['baseline_retained'])"),
      code("audit=json.loads((ROOT/'joint/audit.json').read_text(encoding='utf-8'))\na=audit[0]\ndisplay(pd.DataFrame([{'origin':r['origin'],'整体改善%':r['gain_percent'],**dict(zip(c.METRICS,100*(1-np.array(r['ratios']))))} for r in a['all']['folds']]).round(6))"),
      md('## 为什么未直接升级\n\n虽然全体平均四项改善，但多数区间与最差退步护栏也需要满足。下面按真实流量区间仅做**事后诊断**，这些真实标签不得用于推理门控。'),
      code("d=c.Data();ys=np.concatenate([d.values[o:o+289] for o in c.ALL]);bs=np.concatenate([c.current(o) for o in c.ALL]);ps=np.concatenate([np.load(ROOT/f'joint/candidate_0/{o}.npy',allow_pickle=False) for o in c.ALL])\nrows=[]\nfor name,mask in [('<300k',ys<3e5),('300k–1M',(ys>=3e5)&(ys<1e6)),('>=1M',ys>=1e6)]:\n    er=np.abs(ps[mask]-ys[mask]);eb=np.abs(bs[mask]-ys[mask]);rows.append({'流量范围':name,'点数':int(mask.sum()),'该组MAPE变化%':100*((er/ys[mask]).mean()/(eb/ys[mask]).mean()-1),'该组MAE变化%':100*(er.mean()/eb.mean()-1)})\ndisplay(pd.DataFrame(rows).round(6))"),
      md('## 移除模型与校准对照\n\n移除后把该权重恢复给原基准，其他系数不重拟合。'),
      code("abl=json.loads((ROOT/'joint/ablations.json').read_text(encoding='utf-8'))\ndisplay(pd.DataFrame([{'移除':r['remove'],'六折平均改善%':r['report']['mean_gain_percent'],'指标改善数':r['report']['metric_wins'],'区间改善数':r['report']['fold_wins']} for r in abl if r['candidate']==0]).round(6))"),
      md('## 后续探索：仅依据预测流量的门控\n\n另行登记5种门控×6组约束，30个DEV拟合和6个校准对照，再固定2个候选复核。选择的门控为 g=b/(b+1,000,000)，b是原方案预测，完全不使用未来真值。原固定权重实验仍保留原结果。**这是观察先前CONF失败后提出的探索，仍不是盲测。**'),
      code("gate_result=json.loads((ROOT.parent/'foundation_gate_20261018/runs/confirmation.json').read_text(encoding='utf-8'))\ngate=gate_result['candidates'][0]\ndisplay(pd.DataFrame([{'candidate':r['name'],'DEV平均改善%':r['development']['mean_gain_percent'],'CONF平均改善%':r['confirmation']['mean_gain_percent'],'六折平均改善%':r['all']['mean_gain_percent'],'改善指标':r['all']['metric_wins'],'改善区间':r['all']['fold_wins'],'最大退步%':r['all']['worst_single_deterioration_percent']} for r in gate_result['candidates']]).round(6))\ndisplay(pd.DataFrame([gate['all']['metric_gain_percent']]).round(6))"),
      code("co=gate['recipe']['coefficients'];b=np.array([100_000.,1_000_000.,10_000_000.]);g=b/(b+1e6)\ndisplay(pd.DataFrame({'原方案预测流量':b,'Toto实际修正权重':co[0]*g}).round(6))\ncumulative=json.loads((ROOT/'cumulative_gate_comparison.json').read_text(encoding='utf-8'))\nprint('直接相对最初同起点融合的累计改善%:',round(cumulative['mean_gain_percent'],6))"),
      md('## 复现和结论\n\n本轮推荐更新为流量门控Toto候选：五项平均改善、5/6区间整体改善，较前版平均下降约0.871%。这是新的融合收益，纯LSTM未升级。复现最新CSV请用 `foundation_gate_20261018/predict_frozen.py`，输入缓存可由默认latest资源包恢复；深入重算本Notebook需history包。原四家固定融合复算仍用joint.py evaluate / deliver.py，不可误当成最终推荐。预训练权重按固定revision另行下载，不在共享仓库；官方隐藏测试与班级排名未知。')]
    nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
    NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbf.write(nb,root)
    assert all(cell.execution_count is not None for cell in nb.cells if cell.cell_type=='code')
    print('EXECUTED_NOTEBOOK',root)
if __name__=='__main__':main()
