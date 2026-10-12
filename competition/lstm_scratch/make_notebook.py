"""Fill the notebook initially scaffolded with the installed notebook skill template."""
from pathlib import Path
import nbformat as nbf

path=Path(__file__).parent/'output/jupyter-notebook/lstm-experiment.ipynb'
nb=nbf.read(path,as_version=4)
md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
nb.cells=[
 md('# 从零训练 LSTM：217 小区公平比较\n\n目标：仅用比赛训练数据学习未来 289 步，同时检验是否能追平现有融合方案。先理解协议，再看结果；没有运行产物时明确显示尚未完成。'),
 md('## 1. 环境与复现\n训练用命令行执行，避免 Notebook 隐藏状态。这里读取 CSV 和已保存结果，不启动耗时搜索。'),
 code("from pathlib import Path\nimport sys, json\nimport numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'lstm_lab').is_dir())\nsys.path.insert(0, str(ROOT))\nfrom lstm_lab.core import Data, DEV, AUDIT, FINAL, HORIZON, METRICS, seasonal, metrics\nDATA = Data()\nRUN = ROOT / 'runs' / 'main'\nprint('Data hash:', DATA.fingerprint['train_sha256'])\nprint('Shape:', DATA.values.shape)"),
 md('## 2. 时间协议\n每折的模型和标准化只看起点之前。开发折有重叠；最后一段是本轮冻结后的历史检验，不是全新的盲测。'),
 code("pd.DataFrame([{'origin': o, 'start': str(DATA.timestamps[o]), 'end': str(DATA.timestamps[o+288]), 'role': 'development' if o in DEV else 'historical audit' if o == AUDIT else 'official prediction'} for o in [*DEV,AUDIT,FINAL]])"),
 md('## 3. 基线和第 289 步\n一天是 288 点。第 289 个待预测点的“昨天同一时刻”已经位于未知未来，应使用更早的可见值，不能把真实答案传进模型。'),
 code("p = seasonal(DATA.values, FINAL, 'naive')\nassert np.array_equal(p[-1], DATA.values[1440])\npd.DataFrame([{'origin': o, **metrics(DATA.values[o:o+289], seasonal(DATA.values,o))} for o in DEV])"),
 md('## 4. LSTM 怎样学\nLSTM 用遗忘门 $f_t$、输入门 $i_t$ 更新记忆：$c_t=f_t\\odot c_{t-1}+i_t\\odot\\tilde c_t$，再用输出门形成 $h_t=o_t\\odot\\tanh(c_t)$。\n\n直觉：它决定哪些旧信息继续保留、哪些新变化写入。基础版把最后的隐藏状态映射成 289 个预测；改进版在同钟点历史轮廓上学习修正。\n\n例如：历史同钟点通常是 100 万，模型可以学习今天近期整体偏高的修正，而不必每次从头学习整条日周期。修正是否有效必须通过消融证明。'),
 md('## 5. 学习曲线和多折成绩\n对数损失便于处理小区量级差异，但不等于官方五指标；模型选择仍读取原始单位的开发折指标。'),
 code("histories = sorted((RUN/'search').glob('*/*/history.json')) if RUN.exists() else []\nif histories:\n    history = pd.DataFrame(json.loads(histories[0].read_text()))\n    fig, axes = plt.subplots(1,2,figsize=(10,3))\n    history.plot(x='epoch',y='train_loss',ax=axes[0],title='Training loss')\n    history.plot(x='epoch',y='selection_ratio',ax=axes[1],title='Development ratio')\n    plt.tight_layout(); plt.show()\nelse:\n    print('尚无正式搜索曲线。')"),
 code("scores = RUN/'reports/experiment_scores.csv'\nif scores.exists():\n    display(pd.read_csv(scores).head(20))\nelse:\n    print('完整搜索尚未生成成绩表；不根据检查流程的短训练推断模型胜负。')"),
 md('## 6. 冻结后的比较\n分别看 MAE、RMSE、MAPE 和两个 Masked MAPE。内部相对分数不是官方总分。不要看到这一段结果后重新选择种子、权重或小区模型。'),
 code("audit=RUN/'audit.json'\nif audit.exists():\n    result=json.loads(audit.read_text())\n    table=pd.DataFrame([result['reference'],result['scores']],index=['Fusion','Scratch LSTM'])[METRICS]\n    display(table); print(result['decision'])\n    table.div(table.iloc[0]).T.plot.bar(rot=0,figsize=(9,3),ylabel='Error / fusion error'); plt.axhline(1,color='gray',ls='--'); plt.show()\nelse:\n    print('最终历史检验未完成。')"),
 md('## 7. 算力和实验结论\n用同一块卡、同一完整预测任务比较。预训练模型本次不需要训练，不表示其历史预训练成本为零。三个随机种子的波动只描述优化稳定性，不代表拥有三个独立时间测试集。'),
 code("for name in ['benchmark.json','reference/benchmark.json','reports/status.json']:\n    p=RUN/name\n    if p.exists():\n        value=json.loads(p.read_text())\n        print(name)\n        display(value if name.endswith('status.json') else {k:v for k,v in value.items() if k!='warm_seconds'})\n    else:\n        print(name, ': 待实际运行')"),
 md('## 8. 需要你自己解释的三个问题\n1. 去掉季节残差后，哪个指标变化最大，为什么？\n2. 为什么 RMSE 更好并不一定意味着 MAPE 更好？\n3. 当模型没有打败融合基准时，哪些证据能区分数据不足和实现问题？\n\n结论须来自实际实验。不能用网络层数或 GPU 利用率代替泛化效果。')]
nbf.validate(nb); nbf.write(nb,path)
print(path)
