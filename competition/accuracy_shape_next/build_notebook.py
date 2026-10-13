"""Fill and execute the experiment skill template from fixed saved evidence."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent;path=ROOT/'output/jupyter-notebook/shape-review.ipynb'
nb=nbf.read(path,as_version=4);md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
nb.cells=[
md('# 新基准下的中流量与预测形状实验\n\n直接比较上一轮五指标候选asinh_c288_q35_mean。优先五指标均值全改善、多数区间平均改善；四指标备用。历史已反复曝光，不是新盲测。'),
code('''from pathlib import Path
import sys,json,numpy as np,pandas as pd
from IPython.display import display
np.random.seed(42)
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'shape.py').exists())
sys.path.insert(0,str(root))
import shape as s
b=s.b
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
display(pd.DataFrame({'origin':b.ALL,'start':[str(b.Data().timestamps[o]) for o in b.ALL],'role':['DEV' if o in b.DEV else 'fixed confirmation' for o in b.ALL]}))'''),
md('## 机制和对照\n\n纯LSTM对中流量可见训练标签增加相对误差/偏差目标，推理不按真值分组。融合对固定专家采用预测负载、已知步长与最大最小收益目标，含匹配纯校准。曲线分支将72步已知历史接在289步预测之前，仅处理这些数值。三路线冻结后才进行18组联合选择。'),
code('''screen=read(root/'runs/screen.json')
display(pd.DataFrame([{'setting':r['name'],'DEV mean gain %':r['current']['mean_gain_percent'],'weakest metric gain %':r['current']['weakest_mean_metric_gain_percent'],'feasible':r['feasible']} for r in screen]).sort_values('DEV mean gain %',ascending=False).head(10))
print('注意：奇数窗口中值在单调log变换下等价，raw/log中值设置不算独立新机制。')
print('曲线冻结：',[r['name'] for r in read(root/'runs/frozen.json')['selected']])
print('联合冻结：',[r['name'] for r in read(root/'runs/joint_frozen.json')['selected']])'''),
md('## 独立公式复算\n\n重新加载保存预测，直接计算五指标，再相对新基准逐折求比。全六折均值与每折结果都保留。'),
code('''import audit
packet=read(root/'audit_packet.json')['candidates']
recomputed=[]
for item in packet:
 r=audit.evaluate(item['predictions']);recomputed.append({'name':item['name'],**r['current']})
display(pd.DataFrame([{'name':r['name'],**{k:v for k,v in r.items() if k not in ['name','metric_gain_percent']},**r['metric_gain_percent']} for r in recomputed]).round(6))
decision=read(root/'runs/retention_decision.json')
print('保留规则结果：',decision['preferred'])
print('候选：',decision['candidate']['name'] if decision['candidate'] else '保持上一轮候选')'''),
md('## 相同时间戳只计一次的辅助检查\n\n六个区间有重叠。同一真实时刻取最早/最近预测起点两种规则，分别偏向较长/较短预测跨度。这个聚合口径用于暴露对重复时间与跨度的敏感性，不能当作独立盲测或显著性证明，也不用于修改权重。'),
code('''secondary=read(root/'runs/timestamp_audit.json')
display(pd.DataFrame(secondary['choices']).T)
display(pd.DataFrame([{'name':r['name'],'rule':r['rule'],'mean gain %':r['mean_gain_percent'],'improved metrics':r['improved_metrics']} for r in secondary['results']]).round(6))'''),
md('## 新候选逐区间收益\n\n绿色为改善，红色为退步；即使均值五项改善也要保留局部退步。'),
code('''seed_rows=read(root/'runs/seed_audit.json')['results']
display(pd.DataFrame([{'name':r['name'],'pure seed':r['seed'],'mean gain %':r['all_six']['current']['mean_gain_percent'],'mean metric wins':r['all_six']['current']['mean_metric_wins'],'improved origins':r['all_six']['current']['improved_origins']} for r in seed_rows]).round(6))
print('种子替换仅用于诊断，不能据此重新挑选主候选。所有非主变体（包括失败变体）均另存为exploratory。')'''),
code('''import matplotlib.pyplot as plt
chosen=decision['candidate']
if chosen:
 gains=100*(1-np.array([r['current_ratios'] for r in chosen['folds']]))
 fig,ax=plt.subplots(figsize=(7,4.5));limit=max(.05,float(abs(gains).max()))
 ax.imshow(gains,cmap='RdYlGn',vmin=-limit,vmax=limit,aspect='auto')
 ax.set_xticks(range(5),b.METRICS);ax.set_yticks(range(6),[str(o) for o in b.ALL]);ax.set_title(chosen['name']+' gain (%)')
 for i in range(6):
  for j in range(5):ax.text(j,i,f'{gains[i,j]:+.3f}',ha='center',va='center',fontsize=9)
 fig.tight_layout();fig.savefig(root/'output/selected-gains.png',dpi=160);plt.show()
else:print('本轮没有通过保留规则的新候选。')'''),
md('## CSV和来源检查'),
code('''data=b.Data();rows=[]
for item in packet:
 if 'csv' not in item:continue
 p=root.parent/item['csv'];df=pd.read_csv(p,parse_dates=['timestamp']);a=df[data.columns].to_numpy()
 assert df.shape==(289,218) and df.columns.tolist()==['timestamp',*data.columns]
 assert pd.DatetimeIndex(df.timestamp).equals(data.timestamps[1728:]) and np.isfinite(a).all() and (a>=0).all()
 rows.append({'name':item['name'],'rows':len(df),'SHA256':b.sha(p)})
display(pd.DataFrame(rows))
assert read(root/'preconfirmation_audit.json')['audit_source_sha256']==b.sha(root/'audit.py')'''),
md('## 学到什么\n\n误差目标之间可能冲突。M3分组是训练/评估中可见真值的定义，实际预测只能基于可见历史与预测值路由。开发约束留出余量有助于筛选，但数据只覆盖少量日期，仍须官方隐藏测试验证。旧权重、旧CSV与失败实验全部保留，比赛未自动提交。')
]
nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3','language':'python'}
nbf.write(nb,path);NotebookClient(nb,timeout=240,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute();nbf.write(nb,path);print('NOTEBOOK_EXECUTED',path)
