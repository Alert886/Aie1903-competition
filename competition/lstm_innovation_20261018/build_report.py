"""Readable failure report and executed teaching notebook from frozen records."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import nbformat
from nbclient import NotebookClient
from innovation import ROOT,DEV,Data,metrics,METRICS,read_json,write_json

def main():
    data=Data();f=read_json(ROOT/'runs/frozen.json');summary=read_json(ROOT/'runs/final_summary.json');rows=[]
    for rank,row in enumerate(f['ranking'],1):
        rows.append(dict(rank=rank,config=row['config']['id'],kind=row['config']['kind'],
            pure_gain_percent=row['comparisons']['best_pure_lstm']['improvement_percent'],
            fusion_gain_percent=row['comparisons']['latest_fusion']['improvement_percent']))
    pd.DataFrame(rows).to_csv(ROOT/'runs/development_rank.csv',index=False)
    # Label-defined slices are diagnostics only; no selection/prediction routing uses them.
    slices=[]
    for origin in DEV:
        y=data.values[origin:origin+289];p=np.load(ROOT/'runs/final/candidate0'/str(origin)/'prediction.npy')
        q=np.load(ROOT.parent/'lstm_accuracy_next/runs/final/ensemble/equal_average'/f'{origin}.npy')
        for name,mask in [('below300k',y<3e5),('300k_to1m',(y>=3e5)&(y<1e6)),('ge1m',y>=1e6)]:
            a=metrics(y[mask],p[mask]);b=metrics(y[mask],q[mask])
            slices.append(dict(origin=origin,band=name,n=int(mask.sum()),
                relative_MAE=a['MAE']/b['MAE'],relative_RMSE=a['RMSE']/b['RMSE'],relative_MAPE=a['MAPE']/b['MAPE'],
                bias_percent=float(100*np.mean(p[mask]-y[mask])/np.mean(y[mask]))))
    pd.DataFrame(slices).to_csv(ROOT/'runs/development_slices.csv',index=False)
    seconds={}
    for name,file,key in [('checks','checks.json','cpu_seconds'),('search','search_time.json','cpu_wall_seconds'),
                          ('frozen_final','final_time.json','cpu_wall_seconds'),('validation','validation.json','cpu_wall_seconds')]:
        seconds[name]=read_json(ROOT/'runs'/file)[key]
    write_json(ROOT/'runs/resource_ledger.json',dict(cpu_stage_wall_seconds=seconds,total_cpu_stage_wall_seconds=sum(seconds.values()),gpu_seconds=0,
              note='Sequential experiment/check stages only; excludes authoring/report rendering and process startup. Not hardware FLOP accounting.'))
    table=[]
    for cid,s in summary.items():
        a=s['sixfold']['comparisons']['best_pure_lstm'];b=s['sixfold']['comparisons']['latest_fusion']
        table.append(f"| {cid} / {s['config']['id']} | {-a['improvement_percent']:.4f}% | {-b['improvement_percent']:.4f}% | {a['improved_folds']}/6 |")
    readme='''# 闭式 Ridge 与历史检索新对照（2026-10-18）

本轮没有提高准确率，不替换现有模型。它是纯比赛数据的新增线性/非参数对照，**不是 LSTM 升级**。完成 20 组×3 开发区间，按预登记规则冻结前两组，再检验三个确认区间及训练全量候选。全部历史均被重复查看过，不能称为盲测。

| 固定候选 | 相对最佳纯 LSTM 的平均误差增幅 | 相对最新融合的平均误差增幅 | 改善的区间 |
|---|---:|---:|---:|
'''+ '\n'.join(table)+'''

两候选五项指标均值都未胜过任一主对照。最好的 Ridge 主要差在 MAPE；近期短窗口相似的轨迹不一定有相似的未来整天形状，检索更差。这个解释是诊断推断，不是已证明的因果结论。没有据此反复修改确认区间配方，也没有进一步放大神经网络。

## 先看什么

1. `protocol.json`：方法、20组有限矩阵、选择顺序、因果边界。
2. `runs/frozen.json`、`runs/development_rank.csv`：全部开发结果及冻结前两项。
3. `runs/final_summary.json`：开发、确认、六折五指标原值及相对误差。
4. `output/jupyter-notebook/innovation.ipynb`：已执行的解释与诊断。
5. `runs/validation.json`、`runs/resource_ledger.json`：复现验证和资源记录。

## 方法与限制

- **Ridge**：288点输入池化为多尺度统计；末段24/72/288点确定过去可见的归一化；13个预测步线性基函数共享回归系数，闭式求解季节基线的对数残差。与旧的梯度训练线性模型机制不同。没有逐小区挑选外部模型。
- **检索**：48/96点原始上下文跨小区相似度，K=8/32，时钟门控无/±1小时；检索轨迹的完整289点后续必须在当前查询起点之前。仅原始数值归一化距离，没有预训练嵌入。
- 第289步的同钟点基线显式排除查询起点及以后。576折没有直接观测的训练第289步标签，模型通过共享系数外推；没有填造标签。
- 纯训练模块 `innovation.py` 不读取外部预测；旧纯LSTM与最新融合缓存仅由 `evaluate.py` 用来比较。
- 这两个算法没有随机初始化、随机分组或优化轨迹，因此没有伪造三份种子结果。已验证独立进程载入所有14份固定模型与缓存逐位一致。
- 重新求解线性方程与原缓存的最大相对数值差约3.8e-15；相同内存布局下仅修改未来后缀的重训结果逐位相同。两者与固定权重重载是不同的检查，记录在 `runs/retrain_layout_diagnostic.json`、`runs/validation.json`。

## 运行

在本目录运行，Python3、NumPy、pandas 即可做模型训练/预测；报告另需 nbformat、nbclient、ipykernel。环境具体版本在 `runs/registration.json` 与 `requirements-record.txt`。需要保留同级 `lstm_scratch/lstm_lab/core.py` 和其比赛数据；评估还需同级两套基准缓存。

```bash
python checks.py
python innovation.py search
python validate.py
python predict.py --candidate candidate0 --origin 1728 --output reproduced_candidate0.csv
```

已交付目录含冻结状态；`search` 安全复用匹配哈希的缓存。全新重现实验应复制源码、原始数据及评估基准到新目录后依次执行 `innovation.py register`、`innovation.py search`、`evaluate.py freeze`、`evaluate.py final`、`validate.py`。不要覆盖旧冻结。

全量研究CSV位于 `runs/final/candidate0/1728/candidate.csv` 和 `candidate1/1728/candidate.csv`。它们格式合格但准确率更差，**不是新的推荐提交文件**。每个模型 `model.npz` 包含可见历史、回归系数/参数配置，可不依赖预测缓存重建。未提交比赛。

## 参考

- [SearchCast 论文](https://arxiv.org/abs/2606.27282)、[官方 GitHub](https://github.com/SakanaAI/SearchCast)：闭式回归及输入处理启发。
- [DuoTS 论文](https://arxiv.org/abs/2610.03491)：历史相似轨迹与后续检索启发。
- [在线交通 Ridge 论文](https://arxiv.org/abs/2606.17613)：短预测交通回归参考；其测试时真值更新与周滞后不适用本比赛，均未采用。

前两项为近期预印本。本实现仅借鉴原则，不声称完整复现论文，也没有引入其权重、数据或预测。
'''
    (ROOT/'README.md').write_text(readme,encoding='utf-8')
    import importlib.metadata as md
    (ROOT/'requirements-record.txt').write_text('\n'.join(f'{n}=={md.version(n)}' for n in ['numpy','pandas','nbformat','nbclient','ipykernel'])+'\n',encoding='utf-8')
    nbpath=ROOT/'output/jupyter-notebook/innovation.ipynb';nb=nbformat.read(nbpath,as_version=4)
    cells=[nbformat.v4.new_markdown_cell('# 闭式 Ridge 与因果检索\n\n本轮是两个纯数据对照，不是LSTM升级；失败也完整保留。所有历史均已曝光。'),
     nbformat.v4.new_code_cell("from pathlib import Path\nimport json, numpy as np, pandas as pd\nroot = Path.cwd()\nif not (root/'runs/frozen.json').exists():\n    root = next(p for p in root.parents if (p/'runs/frozen.json').exists())\nread=lambda p: json.loads((root/p).read_text(encoding='utf-8'))\nfrozen=read('runs/frozen.json')\nsummary=read('runs/final_summary.json')\nlen(frozen['ranking'])"),
     nbformat.v4.new_markdown_cell('## 为什么尝试\n\n数据只有6天，增加网络容量未必有足够信息。闭式Ridge减少随机优化因素；检索把历史真实后续作为非参数证据。相似上下文不能保证未来相似，所以两种方法都必须回测。'),
     nbformat.v4.new_code_cell("pd.read_csv(root/'runs/development_rank.csv')"),
     nbformat.v4.new_markdown_cell('## 目标函数与因果边界\n\nRidge以 `phi(t)ᵀ W B(h)` 预测相对过去季节基线的残差，最小化可见标签的加权平方误差加L2惩罚。B(h)是13个线性基函数；576折的h=288没有标签，靠邻近预测步共享系数。检索要求 `候选起点+289≤查询起点`，未来真值永远不是输入。'),
     nbformat.v4.new_code_cell("[{ 'candidate':cid, **s['sixfold']['comparisons']['best_pure_lstm']} for cid,s in summary.items()]"),
     nbformat.v4.new_code_cell("[{ 'candidate':cid, **s['sixfold']['comparisons']['latest_fusion']} for cid,s in summary.items()]"),
     nbformat.v4.new_markdown_cell('## 开发区间诊断\n\n以下真值流量分段只用于评估，未用于推理路由。数值大于1表示误差高于旧纯LSTM。'),
     nbformat.v4.new_code_cell("pd.read_csv(root/'runs/development_slices.csv').groupby('band')[['relative_MAE','relative_RMSE','relative_MAPE','bias_percent']].mean()"),
     nbformat.v4.new_code_cell("audit=read('runs/validation.json')\nassert audit['passed'] and len(audit['rows'])==14\nread('runs/resource_ledger.json')"),
     nbformat.v4.new_markdown_cell('## 复现固定权重\n\n以下代码从NPZ系数和可见历史重建，不加载外部模型或已保存预测作为输入。'),
     nbformat.v4.new_code_cell("import sys\nsys.path.insert(0,str(root))\nfrom predict import reconstruct\np=reconstruct('candidate0',1728)\nassert np.array_equal(p,np.load(root/'runs/final/candidate0/1728/prediction.npy'))\np.shape"),
     nbformat.v4.new_markdown_cell('## 结论\n\n20组新对照没有提升，不替换旧纯LSTM或最新融合。停止扩大检索矩阵，GPU用量为0。六折属于复用历史回测，官方隐藏测试仍未观察。')]
    nb.cells=cells;nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
    NotebookClient(nb,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(nb,nbpath);print('REPORT_AND_NOTEBOOK_COMPLETE')

if __name__=='__main__':main()
