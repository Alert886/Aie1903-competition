from pathlib import Path
import nbformat as nbf
root=Path(__file__).parent
path=root/'output/jupyter-notebook/research-experiment.ipynb'
nb=nbf.read(path,as_version=4)
md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
nb.cells=[
md('# 从零训练循环模型：容量、结构与计算效率\n\n研究问题：在仅有六天、217 个小区的历史数据时，哪些机制能改善未来 289 点的预测？所有权重从随机值开始，不使用外部数据或教师输出。显存使用量不是准确率指标。'),
code("from pathlib import Path\nimport sys,json\nimport numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'research').is_dir())\nsys.path.insert(0,str(ROOT))\nfrom research.common import Data,BASE,DEV,AUDIT,FINAL,METRICS\nfrom research.protocol import SOURCES,AMENDMENT,matrix\nfrom research.model import Forecaster\nDATA=Data(); RUN=ROOT/'runs/main'; REPORT=RUN/'reports'\nprint('Training shape:',DATA.values.shape)\nprint('Train hash:',DATA.fingerprint['train_sha256'])"),
md('## 1. 先检查比赛协议\n开发折均预测 289 点，但标签区间相互重叠，不能当作三个独立测试集。最后一段在选型冻结后才评分一次。旧项目曾经查看全部历史日期，因此这是历史检验，隐藏测试集结论仍未知。'),
code("display(pd.DataFrame([{'origin':o,'start':str(DATA.timestamps[o]),'end':str(DATA.timestamps[o+288]),'role':'development' if o in DEV else 'audit' if o==AUDIT else 'official prediction'} for o in [*DEV,AUDIT,FINAL]]))\nprint('576 + 289 > 720:',576+289>720)\nprint('A 576-point complete training input is incompatible with the first development fold.')"),
md('## 2. 论文、GitHub 与实际采用范围\n参考机制不等于使用预训练模型，也不等于完整复现原论文。下表明确列出适配方式。2026 年预印本与已发表会议论文分开标明，不能仅凭“最新”判断更适合本数据。'),
code("display(pd.DataFrame(SOURCES)[['topic','paper','url','use']])\ndisplay(pd.DataFrame([{'direction':k,'reason':v} for k,v in AMENDMENT['not_adopted'].items()]))"),
md('## 3. 模型结构与直觉\n输入先按窗口处理，再分成时间块；共享循环编码器提取历史规律。多尺度把细粒度波动和更慢的变化分别编码。未来已知的钟点信息作为查询，读取历史状态，并修正同钟点几何平均基线。跨小区模块只混合已观察到的历史，不使用未来其他小区的真值。\n\n标准 LSTM 的记忆更新是 $c_t=f_t\\odot c_{t-1}+i_t\\odot\\tilde c_t$。矩阵记忆实验则把记忆扩展为矩阵 $C_t=f_t C_{t-1}+i_t k_t v_t^T$，用查询 $q_t$ 读取并归一化。直觉上，向量记忆保存状态，矩阵记忆还能够保存键和值之间的关联；这是否对六天的数据有利，必须靠实验。\n\n例如，把 12 个五分钟点组成一个一小时块，可把 288 个递归位置缩短为 24 个，同时保留块内数值。输出最后一个块只取需要的值，第 289 点仍只能使用起点之前的历史。'),
code("configs=matrix()\nrows=[]\nfor c in configs:\n    model=Forecaster(c)\n    rows.append({'name':c.name,'kind':c.kind,'parameters':sum(p.numel() for p in model.parameters()),'history':c.lookback,'patch':c.patch,'hidden':c.hidden,'layers':c.layers,'loss':c.loss,'batch':c.batch_size,'precision':c.precision})\n    del model\ndisplay(pd.DataFrame(rows))"),
md('## 4. GPU 吞吐和显存\n比较同一个小 LSTM 在两种数据准备方式下的前向、反向和数据供给耗时。使用设备常驻数组的结果不包含优化器更新、验证和保存权重，不能直接等同于整轮实验加速比。较低的显存占用并不意味着 GPU 算术单元空闲。'),
code("p=ROOT/'runs/verification/throughput.json'\nif p.exists():\n    speed=json.loads(p.read_text())\n    display(pd.DataFrame([{ 'backend':k,**{a:b for a,b in speed[k].items() if a!='times'}} for k in ['cpu','gpu']]))\n    print('Measured speedup:',speed['speedup'])\nelse: print('待下载实际吞吐测量结果。')"),
md('## 5. 开发折结果与容量\n比较五项原始指标，并列出内部相对误差均值。误差比值小于 1 表示优于对齐融合基准；它不是官方综合分。参数量图中的不同点还可能具有不同机制，不能把散点相关性当作容量的因果效果。'),
code("p=REPORT/'development_comparison.csv'\nif p.exists():\n    development=pd.read_csv(p)\n    display(development.drop(columns='config').head(20))\n    for name,g in development.groupby('backend'):\n        plt.scatter(g.parameters,g.relative_mean,label=name,alpha=.7)\n    plt.xscale('log'); plt.axhline(1,color='gray',ls='--'); plt.xlabel('Parameters'); plt.ylabel('Mean error / fusion error'); plt.legend(); plt.show()\nelse: print('正式搜索尚未结束，不用短运行结果宣称模型胜负。')"),
md('## 6. 消融与随机种子\n消融在同一最优扩展配置下移除一个已启用机制，保持相同训练上限和早停规则。多种子描述优化波动，不增加独立时间测试集数量。'),
md('结构搜索后另登记胜出结构的损失与学习率精调，见 `refinement_plan.json`；它发生在开发阶段，不能写成最初就固定的 27 组配置。季节残差开启时预测头从零修正开始，关闭时采用默认随机初始化，因此这项差异反映完整训练配置，不能全部归因于残差公式。'),
code("for name in ['confirmed_ablations.csv','seed_comparison.csv']:\n    p=REPORT/name\n    if p.exists(): print(name); display(pd.read_csv(p))\n    else: print(name,'待完成')"),
md('## 7. 冻结后的历史检验\n下列结果产生后不能再改模型、轮数或混合权重。按小区、前中后段和峰值观察失败模式，用于解释而非重新选型。'),
code("if (RUN/'audit.json').exists():\n    audit=json.loads((RUN/'audit.json').read_text())\n    display(pd.read_csv(REPORT/'audit_comparison.csv'))\n    display(pd.read_csv(REPORT/'horizon_and_peaks.csv'))\n    print('Predeclared decision:',audit['decision'])\nelse: print('尚未进行最终历史检验。')"),
md('## 8. 成本、候选与复现\n分别报告最终一次重训耗时、全部实验占用时间、推理中位数/P95、参数和权重大小。预训练模型的历史训练成本未知；冷启动不包含 Python 解释器启动。'),
code("p=REPORT/'costs.json'\nif p.exists():\n    costs=json.loads(p.read_text())\n    print('Selected final training seconds:',costs['selected_final_training_seconds'])\n    print('Total occupied GPU hours:',costs['total_occupied_gpu_hours'])\n    models={'scratch':costs['selected'],'fusion':costs['foundation']['fusion']}\n    models.update(costs.get('foundation_solo',{}))\n    keys=['cold_model_load_features_first_forecast_seconds','median_seconds','p95_seconds','parameters','weight_bytes','peak_allocated_bytes']\n    display(pd.DataFrame([{'model':name,**{key:value.get(key) for key in keys}} for name,value in models.items()]))\nif (RUN/'candidate.csv').exists():\n    candidate=pd.read_csv(RUN/'candidate.csv')\n    assert candidate.shape==(289,218) and candidate.columns.tolist()==['timestamp',*DATA.columns]\n    assert np.isfinite(candidate[DATA.columns].to_numpy()).all() and (candidate[DATA.columns]>=0).all().all()\n    print('Candidate checked; not submitted.')"),
md('## 9. 需要你自己解释的问题\n1. 如果把参数扩大百倍却没有降低回测误差，哪些证据更支持过拟合，哪些更支持训练没收敛？\n2. 为什么预测峰值更准，MAPE 却可能变差？\n3. 窗口归一化、同钟点基线和 LSTM 各自解决什么问题？如何用消融区分？\n4. 同一批数据供给更快，为什么整体训练不一定同比例加速？\n\n可复现检查、合理引用和失败分析都是项目成果；不会把拼接已有机制描述成发明新算法。')
]
nb.cells[-1].source=nb.cells[-1].source.replace('## 9.','## 11.')
nb.cells[-1:-1]=[
md('## 9. 最终配置的学习曲线\n图中比较同一冻结配置在三个开发折上的训练损失与验证误差。训练损失继续下降而验证误差回升，说明增加轮数不一定改善泛化；正式训练轮数已经提前固定，不能根据历史检验重新选择。'),
code("if (RUN/'frozen.json').exists():\n    frozen=json.loads((RUN/'frozen.json').read_text())\n    display(pd.DataFrame([{'seed':m['config']['seed'],'epochs':m['epochs'],'hidden':m['config']['hidden'],'layers':m['config']['layers'],'loss':m['config']['loss']} for m in frozen['members']]))\n    print('Frozen mode:',frozen['selected']['mode'])\n    fig,axes=plt.subplots(1,2,figsize=(11,3))\n    for fold in frozen['selected']['replicas'][0]['folds']:\n        remote=fold['directory'].replace('\\\\','/')\n        relative=remote.split('runs/main/',1)[1]\n        base=ROOT if frozen['selected']['backend']=='v2' else BASE\n        history=pd.DataFrame(json.loads((base/'runs/main'/relative/'history.json').read_text()))\n        axes[0].plot(history.epoch,history.train_loss,label=str(fold['origin']))\n        axes[1].plot(history.epoch,history.selection_ratio,label=str(fold['origin']))\n    axes[0].set(title='Training objective',xlabel='Epoch'); axes[1].set(title='Development relative error',xlabel='Epoch')\n    for ax in axes: ax.legend(title='Forecast origin')\n    plt.tight_layout(); plt.show()\nelse: print('尚未冻结，不展示事后选择的学习曲线。')"),
md('## 10. 实际结论与失败分析\n下面读取已经保存的预测进行解释，不再训练、不挑选单个种子、不改变主候选。'),
code("p=REPORT/'interpretation.json'\nif p.exists():\n    interpretation=json.loads(p.read_text())\n    display(pd.DataFrame([interpretation['audit_error_increase_percent']],index=['Scratch error change vs fusion (%)']))\n    for paragraph in interpretation['diagnosis']: print(paragraph+'\\n')\n    display(pd.read_csv(REPORT/'fixed_single_vs_ensemble.csv'))\nelse: print('结果解释尚未生成。')"),
]
for cell in nb.cells:
    if cell.cell_type=='code': cell.source=cell.source.replace('.read_text()', ".read_text(encoding='utf-8')")
    if cell.cell_type=='code' and "models.update(costs.get('foundation_solo',{}))" in cell.source:
        cell.source=cell.source.replace("models.update(costs.get('foundation_solo',{}))","models.update(costs.get('foundation_solo',{}))\n    single=REPORT/'single_member_benchmark.json'\n    if single.exists(): models['scratch seed42']=json.loads(single.read_text())")
nbf.validate(nb); nbf.write(nb,path)
print(path)
