"""Populate the skill template and execute fixed accuracy-first results only."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
path=ROOT/'output/jupyter-notebook/accuracy-review.ipynb'
nb=nbf.read(path,as_version=4);md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
nb.cells=[
md('# 精度优先：新专家与联合验证\n\n本轮不把训练或推理速度纳入排名。优先五项指标均值都改善并且多数历史区间改善；四项作为备选。所有历史窗口都已曝光且有重叠，结果是历史回测，非独立盲测。'),
code('''from pathlib import Path
import sys, json, numpy as np, pandas as pd
from IPython.display import display
np.random.seed(42)
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'joint.py').exists())
sys.path.insert(0,str(root))
import joint
b=joint.b
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
protocol=read(root/'protocol.json')
display(pd.DataFrame({'起点':b.ALL,'起始时间':[str(b.Data().timestamps[o]) for o in b.ALL],'用途':['DEV' if o in b.DEV else '固定确认' for o in b.ALL]}))'''),
md('## 假设与预登记\n\n24种从零LSTM结构比较多尺度历史、相关小区上下文、三类预测头及短期锚定。融合路线增加多尺度和低秩历史误差、新目标与树容量。联合阶段只接入上游开发冻结的少数候选，比较全局、已知预测步长、预测负载分组；标签不参与推理分组。完整规则和预绑定修改快照保存在协议中。'),
code('''print('联合配置上限:',protocol['maximum_configurations'])
frozen=read(root/'runs/frozen.json')
display(pd.DataFrame([{ '候选':r['name'],'开发平均改善%':r['current']['mean_gain_percent'],'开发最弱指标改善%':r['current']['weakest_mean_metric_gain_percent'],'约束满足':r['feasible']} for r in frozen['selected']]).round(6))
assert frozen['source_sha256']==b.sha(root/'joint.py')
assert frozen['protocol_sha256']==b.sha(root/'protocol.json')'''),
md('## 六折逐项复算\n\n正数为误差下降。先逐区间计算相对当前quantile15基准的误差比，再对区间及五指标等权平均。下面重新加载预测并计算，不只显示汇总JSON。'),
code('''confirmed=read(root/'runs/confirmation.json')
results={}
for item in confirmed['results']:
 name=item['name'];ps={}
 for o in b.ALL:
  category='development' if o in b.DEV else 'confirmation'
  ps[o]=np.load(root/f'runs/{category}/{name}/{o}.npy')
 report=joint.known.report(ps,b.ALL)
 assert report==item['all_six']
 results[name]=report
display(pd.DataFrame([{'候选':name,'平均改善%':r['current']['mean_gain_percent'],'改善区间数':r['current']['improved_origins'],**r['current']['metric_gain_percent']} for name,r in results.items()]).round(6))'''),
md('## 区间与指标\n\n热图用相对当前方案的变化，避免只用平均数隐藏某一区间的退步。红色表示变差，绿色表示改善。'),
code('''import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,len(results),figsize=(6*len(results),4.5),squeeze=False)
for ax,(name,r) in zip(axes[0],results.items()):
 gain=100*(1-np.array([x['current']['ratios'] for x in r['folds']]))
 limit=max(.05,float(abs(gain).max()))
 ax.imshow(gain,cmap='RdYlGn',vmin=-limit,vmax=limit,aspect='auto')
 ax.set_xticks(range(5),b.METRICS);ax.set_yticks(range(6),[str(o) for o in b.ALL]);ax.set_title(name+' gain (%)')
 for i in range(6):
  for j in range(5):ax.text(j,i,f'{gain[i,j]:+.2f}',ha='center',va='center',fontsize=8)
fig.tight_layout();fig.savefig(root/'output/metric-gains.png',dpi=160);plt.show()'''),
md('## 候选文件检查\n\n最终1728起点没有公开标签，只检查CSV结构与预测数值。历史成绩不能当作官方隐藏测试成绩。'),
code('''data=b.Data();exports=[]
for item in confirmed['results']:
 p=root/'runs/final'/item['name']/'candidate.csv'
 df=pd.read_csv(p,parse_dates=['timestamp']);a=df[data.columns].to_numpy()
 assert df.shape==(289,218) and df.columns.tolist()==['timestamp',*data.columns]
 assert pd.DatetimeIndex(df.timestamp).equals(data.timestamps[1728:])
 assert np.isfinite(a).all() and (a>=0).all() and b.sha(p)==item['csv_sha256']
 exports.append({'候选':item['name'],'行数':len(df),'列数':a.shape[1],'SHA256':b.sha(p)})
display(pd.DataFrame(exports))'''),
md('## 如何解释\n\n按五项指标、多数区间与最差退步共同决定是否保留。参数更多、训练更久或单个开发区间提升更大，均不足以证明泛化更好。失败配置保留在各工程的screen/frozen/confirmation记录中。旧默认方案和旧CSV保留，提交比赛不会自动执行。')
]
nb.cells += [
md('## 新增基础模型输入变换：五指标候选\n\n36组额外比较在独立目录登记。胜出的最近288点asinh变换、35%分位数专家只进入融合路线。下表来自根节点独立公式复算，分别显示本轮固定基准、上一轮四指标备选及更早强参考，避免混淆提升的参照。'),
code('''audit=read(root/'runs/independent_audit.json')['results']
foundation_names=['asinh_c288_q35_weakest','asinh_c288_q35_mean']
rows=[]
for name in foundation_names:
 for ref in ['current','previous_four_metric_backup','strong']:
  r=audit[name][ref]
  rows.append({'候选':name,'参照':ref,'平均改善%':r['mean_gain_percent'],'改善区间':r['improved_fold_count'],'改善均值指标':r['improved_mean_metric_count'],**r['metric_gains_percent']})
display(pd.DataFrame(rows).round(6))
for name in foundation_names:
 p=root.parent/audit[name]['csv']['path']
 assert b.sha(p)==audit[name]['csv']['sha256']
 df=pd.read_csv(p)
 assert df.shape==(289,218) and np.isfinite(df[data.columns].to_numpy()).all()
print('基础模型独立进程重载：',read(root.parent/'foundation_scale_next/runs/replay.json')['rows'])'''),
code('''fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for ax,name in zip(axes,foundation_names):
 gain=100*(1-np.array([x['current']['ratios'] for x in audit[name]['folds']]))
 limit=max(.05,float(abs(gain).max()))
 ax.imshow(gain,cmap='RdYlGn',vmin=-limit,vmax=limit,aspect='auto')
 ax.set_xticks(range(5),b.METRICS);ax.set_yticks(range(6),[str(o) for o in b.ALL]);ax.set_title(name+' gain (%)')
 for i in range(6):
  for j in range(5):ax.text(j,i,f'{gain[i,j]:+.2f}',ha='center',va='center',fontsize=8)
fig.tight_layout();fig.savefig(root/'output/foundation-gains.png',dpi=160);plt.show()'''),
md('新增平均收益候选相对固定基准改善0.454887%，相对上一轮四指标备选改善0.316976%，两个参照下均为五项均值改善、5/6区间均值改善。它是可保留的小幅改进；尚未证明隐藏测试的大幅提升。纯LSTM三种子组合对旧纯模型改善1.363606%，但对固定融合基准仍差4.442839%。')
]
nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3','language':'python'}
nbf.write(nb,path);NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute();nbf.write(nb,path)
print('Executed notebook:',path)

if __name__=='__main__':pass
