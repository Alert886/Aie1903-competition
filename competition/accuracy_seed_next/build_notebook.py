"""Populate the skill-scaffolded notebook and execute against frozen artifacts."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
path=ROOT/'output/jupyter-notebook/seed-regime-review.ipynb'
nb=nbf.read(path,as_version=4);md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
nb.cells=[
md('# 流量形状、状态门控与多种子\n\n目标：相对上轮固定候选进一步降低五指标误差。优先五项平均均改善、多数区间改善，单区间单指标退步不超过2%。本 Notebook 只重算冻结结果，不启动训练。'),
code("from pathlib import Path\nimport sys, json\nimport numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nROOT = Path.cwd()\nif not (ROOT / 'audit_packet.json').exists():\n    ROOT = next(p for p in ROOT.parents if (p / 'audit_packet.json').exists())\nsys.path.insert(0,str(ROOT))\nimport core as c\npacket = c.read(ROOT/'delivery_selection.json')\nassert c.Data().fingerprint == packet['data']\nprint('Chosen:', packet['selected'])"),
md('## 三个假设\n\n1. 纯 LSTM 分离缓慢变化的流量水平和日内形状，原始尺度均值分支补偿峰值低估。\n2. 融合权重根据历史波动状态变化。状态和分流依据均在预测前可得。\n3. 多种子约束、三组“两折拟合后平均”能否减少对开发区间的依赖？\n\n每条路线先冻结，再冻结联合权重，之后读取本轮复核分数。原冻结阶段没有五项均值全好；最后追加一次两个冻结目标的50/50平均，是看到复核结果后提出的探索实验，不能称为独立验证。原始六个历史区间早已多次使用，存在反复调参偏差。'),
code("rows=[]\nfor item in packet['candidates']:\n    r=item['all_six']\n    rows.append({'candidate':item['name'],'mean_gain_%':r['mean_gain_percent'],'wins':r['mean_metric_wins'],'folds':r['improved_origins'],'max_retreat_%':r['worst_single_deterioration_percent'],**r['metric_gain_percent']})\ndisplay(pd.DataFrame(rows).round(5))"),
md('## 指标复算\n\n先对每个预测起点计算“新误差 / 固定对照误差”，再对六个起点和五项等权平均。该比值不是官方综合分，也不能把多轮改善百分比直接相加。'),
code("selected=next(i for i in packet['candidates'] if i['name']==packet['selected'])\nps={}\nfor key,info in selected['predictions'].items():\n    p=c.PARENT/info['path']; assert c.sha(p)==info['sha256']\n    ps[int(key)]=np.load(p,allow_pickle=False)\nreport=c.report(ps,c.ALL)\nnp.testing.assert_allclose(report['mean_gain_percent'],selected['all_six']['mean_gain_percent'],rtol=0,atol=1e-10)\ndisplay(pd.DataFrame(report['folds'])[['origin','mean_gain_percent']])\nprint('Cumulative vs initial aligned recipe:',packet['selected_vs_initial_aligned']['mean_gain_percent'])"),
code("gain=100*(1-np.array([r['ratios'] for r in report['folds']]))\nfig,ax=plt.subplots(figsize=(8,3.7))\nlimit=max(abs(gain).max(),.01)\nim=ax.imshow(gain,cmap='RdYlGn',vmin=-limit,vmax=limit,aspect='auto')\nax.set_xticks(range(5),c.METRICS);ax.set_yticks(range(6),c.ALL)\nfor i in range(6):\n    for j in range(5):ax.text(j,i,f'{gain[i,j]:+.3f}%',ha='center',va='center',fontsize=9)\nax.set_xlabel('Metric');ax.set_ylabel('Forecast origin')\nfig.colorbar(im,ax=ax,label='Error reduction (%)');fig.tight_layout();plt.show()"),
md('## 消融和纯模型\n\n纯 LSTM 只用本题数据训练。下表相对上一轮最佳纯 LSTM，不能把它与融合的基准混为一谈。原始尺度 MSE 更倾向条件均值；对数空间损失会降低峰值权重，因此分支间可能存在取舍。'),
code("pure=[]\nfor r in packet['pure_results']:\n    if r['seed']=='equal_average':\n        q=r['vs_old_pure'];pure.append({'model':r['name'],'mean_gain_%':q['mean_gain_percent'],**q['metric_gain_percent']})\ndisplay(pd.DataFrame(pure).round(4))\nscreen=c.read(ROOT/'runs/screen.json')\ndisplay(pd.DataFrame([{'name':r['name'],'DEV_gain_%':r['mean_gain_percent'],'metric_wins':r['mean_metric_wins'],'feasible_subfits':r['feasible']} for r in screen]).sort_values('DEV_gain_%',ascending=False).head(12))"),
md('## 重叠和局限\n\n六个区间存在重叠。下面将同一真实时刻的总权重设为1，只作敏感性诊断；它仍不是新的独立测试。分小区结果也只作解释，不用于手动为小区换模型。隐藏测试表现和班级名次尚未知。'),
code("d=selected['diagnostics']\nprint('Overlap-weighted gain:',d['overlap_weighted_mean_gain_percent'])\nprint('Cell MAE wins:',d['cell_MAE_wins'],'/217')\ndisplay(pd.DataFrame(d['horizon_segments']))\ndisplay(pd.DataFrame(d['true_load_bias_diagnostic']))"),
md('## 复现入口\n\n先看同目录 README.md、delivery_selection.json；原冻结阶段 audit_packet.json 未改。`predict_frozen.py --origin 1728 --output 新路径.csv` 从已校验缓存重建最终混合；它不是任意新数据的训练入口。LSTM 训练、权重重载和因果验证在 `lstm_shapelevel_next`，状态门控在 `fusion_regime_next`。历史记录和冻结协议保留，未自动提交比赛。')]
nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
nbf.write(nb,path);print('NOTEBOOK_EXECUTED',path)
