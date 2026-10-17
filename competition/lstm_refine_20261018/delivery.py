"""Validate frozen artifacts and build an executed, compact research notebook."""
import argparse, dataclasses, gc, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import reconstruction as r
import evaluate_ssl as e
from cache_complement import ALL, DEV, CONF, KEYS, arr, BASE

ROOT=Path(__file__).resolve().parent

def audit(device):
    rows=[]
    for c in e.candidates():
        for seed in e.SEEDS:
            cfg=r.Config(**c['config']);cfg.seed=seed
            for origin in ALL:
                path=e.model_folder(cfg,origin)/f'step{c["forecast_steps"]:04}.pt'
                model,bank=r.load(path,origin,device)
                rebuilt=r.infer(model,bank);cached=np.load(ROOT/f'runs/ssl_final/{c["id"]}/{seed}/{origin}.npy')
                if device=='cuda':np.testing.assert_array_equal(rebuilt,cached)
                else:np.testing.assert_allclose(rebuilt,cached,rtol=2e-5,atol=.5)
                rows.append({'candidate':c['id'],'seed':seed,'origin':origin,'weight_sha256':r.sha(path),
                    'prediction_sha256':r.sha(ROOT/f'runs/ssl_final/{c["id"]}/{seed}/{origin}.npy'),
                    'max_absolute_difference':float(abs(rebuilt-cached).max()),'exact':bool(np.array_equal(rebuilt,cached))})
                del model,bank;gc.collect()
        for origin in ALL:
            mean=np.mean([np.load(ROOT/f'runs/ssl_final/{c["id"]}/{s}/{origin}.npy') for s in e.SEEDS],axis=0)
            np.testing.assert_array_equal(mean,np.load(ROOT/f'runs/ssl_final/{c["id"]}/equal_average/{origin}.npy'))
    r.write_json(ROOT/f'runs/ssl_fixed_reload_{device}.json',{'device':device,'rows':rows,'three_seed_means_exact':True})
    print({'reloads':len(rows),'exact':sum(v['exact'] for v in rows),'max_absolute_difference':max(v['max_absolute_difference'] for v in rows)})

def export_csv():
    data=r.Data();rows=[]
    files=list((ROOT/'runs/cache_final').glob('*/1728.npy'))+list((ROOT/'runs/ssl_final').glob('*/equal_average/1728.npy'))
    for p in files:
        pred=np.load(p);assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
        frame=pd.DataFrame(pred,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:])
        out=p.parent/'candidate_official.csv';frame.to_csv(out,index=False,lineterminator='\n')
        read=pd.read_csv(out,parse_dates=['timestamp']);assert read.shape==(289,218)
        assert read.columns.tolist()==['timestamp',*data.columns]
        assert pd.DatetimeIndex(read.timestamp).equals(data.timestamps[1728:])
        np.testing.assert_allclose(read[data.columns].to_numpy(),pred,rtol=5e-15,atol=1e-9)
        rows.append({'file':str(out.relative_to(ROOT)),'sha256':r.sha(out),'rows':289,'columns':218,
            'first_timestamp':str(data.timestamps[1728]),'last_timestamp':str(data.timestamps[-1]),'finite_nonnegative':True})
    r.write_json(ROOT/'runs/csv_validation.json',rows)

def predict_catalog(include_ssl=True):
    data=r.Data()
    catalog={'origins':ALL,'columns':data.columns,'timestamps':{str(o):[str(t) for t in data.timestamps[o:o+289]] for o in ALL},'candidates':{}}
    for c in r.read_json(ROOT/'runs/cache_frozen.json')['candidates']:
        members={};hashes={}
        for idx,(original,weight) in enumerate(c['recipe'].items()):
            template=f'runs/cache_replay_inputs/input{idx}/{{origin}}.npy'
            for origin in ALL:
                dst=ROOT/template.format(origin=origin);dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT.parent/original/f'{origin}.npy',dst)
                hashes[str(dst.relative_to(ROOT)).replace('\\','/')]=r.sha(dst)
            members[template]=weight
        outputs={str(o):hashlib.sha256(np.load(ROOT/f'runs/cache_final/{c["id"]}/{o}.npy').tobytes(order='C')).hexdigest() for o in ALL}
        output_files={str(o):r.sha(ROOT/f'runs/cache_final/{c["id"]}/{o}.npy') for o in ALL}
        catalog['candidates'][f'cache/{c["id"]}']={'members':members,'input_hashes':hashes,'output_array_sha256':outputs,
            'output_npy_sha256':output_files,'output_official_csv_sha256':{'1728':r.sha(ROOT/f'runs/cache_final/{c["id"]}/candidate_official.csv')}}
    for c in e.candidates() if include_ssl else []:
        templates=[];hashes={}
        for seed in e.SEEDS:
            template=f'runs/ssl_models/{c["config"]["name"]}/{seed}/{{origin}}/step{c["forecast_steps"]:04}.pt'
            templates.append(template)
            for origin in ALL:
                relative=template.format(origin=origin);hashes[relative]=r.sha(ROOT/relative)
        catalog['candidates'][f'ssl/{c["id"]}']={'checkpoints':templates,'input_hashes':hashes}
    r.write_json(ROOT/'runs/frozen_predict_catalog.json',catalog)

def build():
    import nbformat
    from nbclient import NotebookClient
    export_csv();predict_catalog()
    refs={'pure9':BASE,**r.read_json(ROOT/'ssl_protocol.json')['external_evaluation_only']}
    r.write_json(ROOT/'runs/reference_manifest.json',{'data':r.Data().fingerprint,
        'references':{name:{str(origin):{'path':f'{relative}/{origin}.npy','sha256':r.sha(ROOT.parent/relative/f'{origin}.npy')} for origin in ALL} for name,relative in refs.items()}})
    cache=r.read_json(ROOT/'runs/cache_confirmation.json');ssl=r.read_json(ROOT/'runs/ssl_confirmation.json')
    r.write_json(ROOT/'runs/delivery_summary.json',{'cache_candidates':cache,'ssl_candidates':ssl,
        'budget':r.read_json(ROOT/'runs/ssl_budget.json'),'frozen_cache_sha256':r.sha(ROOT/'runs/cache_frozen.json'),
        'frozen_ssl_sha256':r.sha(ROOT/'runs/ssl_frozen.json')})
    nbpath=ROOT/'output/jupyter-notebook/refine_experiment.ipynb';nb=nbformat.read(nbpath,as_version=4)
    md=nbformat.v4.new_markdown_cell;code=nbformat.v4.new_code_cell
    nb.cells=[md('''# 纯 LSTM：缓存互补与遮挡重建预训练

本轮分开回答：旧纯模型是否互补；原始历史的遮挡重建是否有助于预测。所有模型只使用比赛训练数据、随机初始化。旧模型预测仅用于固定纯模型组合和独立评估，绝不作为新网络训练输入/标签。

DEV：720/864/1008；冻结后 CONF：576/1152/1439。所有历史都已多轮曝光，窗口有重叠，结果是探索性历史回测，不能当成盲测。'''),
      code("from pathlib import Path\nimport json,numpy as np,pandas as pd\nROOT=Path.cwd()\nif not (ROOT/'runs').exists(): ROOT=ROOT.parents[1]\nread=lambda p:json.loads((ROOT/p).read_text(encoding='utf-8'))\nsummary=read('runs/delivery_summary.json')\nassert summary['budget']['charged_seconds']<=summary['budget']['cap_seconds']\nprint('GPU阶段记账秒数：',round(summary['budget']['charged_seconds'],2))"),
      md('''## 先检查已有纯模型的互补性

固定 33 个“pure9+单头”组合，加 2 个纯三头单纯形拟合。三种子固定等权，不挑种子。先检查存储均值与三份原预测一致，再只用 DEV 选最多两个。所有外部融合只作独立比较。'''),
      code("pd.DataFrame([{k:v for k,v in r.items() if k in ['id','mean_gain_percent','improved_metrics','winning_windows','worst_metric_regression_percent']} for r in read('runs/cache_all_dev_results.json')]).sort_values('mean_gain_percent',ascending=False).head(10)"),
      code("rows=[]\nfor candidate in summary['cache_candidates']:\n for ref,score in candidate['comparisons'].items():\n  rows.append({'candidate':candidate['id'],'reference':ref,'gain_percent':score['mean_gain_percent'],'mean_metrics_better':score['improved_metrics'],'windows_better':score['winning_windows'],'worst_regression_percent':score['worst_metric_regression_percent'],**score['mean_metric_gain_percent']})\npd.DataFrame(rows)"),
      md('''## 新机制：先补历史缺口，再预测未来

借鉴 [PatchTST 论文](https://arxiv.org/abs/2211.14730)与[官方实现](https://github.com/yuqinie98/PatchTST)的遮挡重建思想；没有下载或使用其模型、权重或外部数据。本实现使用自建共享 LSTM 编码器。

每个 288 点窗口划成 24 个长度 12 的块，随机遮挡 10 块，并在 217 小区之间同步。只用可见点计算均值/波动，再重算平滑、跨小区相关和全网统计；重建头不读取季节基线、缓存归一化或全网统计。直觉上，先学会根据上下文补出缺失的一段，可能比直接拟合稀少的未来标签更稳定。

重建损失为遮挡点上标准化 log 流量的均方误差；预测损失沿用点头或正态头加五误差代理。正态点估计是固定经验规则，不声称五指标理论最优。对照中的 masked-supervised 仍读可见过去计算的季节基线，所以它并不是完整隐藏历史辅助信息。'''),
      code("protocol=read('ssl_protocol.json')\npd.DataFrame([{k:c[k] for k in ['name','head','pretrain_steps','supervised_mask','width','lr','seed']} for c in protocol['configs']])"),
      code("pd.DataFrame([{k:v for k,v in r.items() if k in ['forecast_steps','total_updates','mean_gain_percent','improved_metrics','winning_windows']}|{'config':r['config']['name']} for r in read('runs/ssl_all_dev_results.json')]).sort_values('mean_gain_percent',ascending=False)"),
      code("pd.DataFrame([{'name':r['name'],'forecast_steps':r['forecast_steps'],**{k:v['mean_gain_percent'] for k,v in r['comparisons'].items()}} for r in read('runs/ssl_dev_attribution.json')])"),
      code("import matplotlib.pyplot as plt\nfig,axes=plt.subplots(1,2,figsize=(10,3.3))\nfor ax,c in zip(axes,read('runs/ssl_frozen.json')['candidates']):\n name=c['config']['name']\n for origin in [720,864,1008]:\n  h=read(f'runs/ssl_models/{name}/42/{origin}/complete.json')['history']\n  h=[v for v in h if v['stage']=='forecast']\n  ax.plot([v['steps'] for v in h],[v['loss'] for v in h],marker='o',label=str(origin))\n ax.set(title=name,xlabel='Forecast updates',ylabel='Training objective')\n ax.legend(title='Origin');ax.grid(alpha=.2)\nfig.tight_layout();plt.show()"),
      md('''## 冻结后确认、三种子与匹配控制

每个头只按 DEV 选一次配方和轮数，之后固定使用种子 42/1903/2026。额外监督更新数控制用于检查收益是否只是来自更多训练，不用于重新选型。若预训练方案落后，也保留完整失败结果。相同 checkpoint 的重载一致与重复训练的逐位一致是不同要求；本实验只承诺前者，并报告三个种子的变化。'''),
      code("rows=[]\nfor c in summary['ssl_candidates']:\n for ref,s in c['comparisons'].items():\n  rows.append({'candidate':c['id'],'name':c['name'],'seed':c['seed'],'reference':ref,'gain_percent':s['mean_gain_percent'],'metrics_better':s['improved_metrics'],'windows_better':s['winning_windows'],'worst_regression_percent':s['worst_metric_regression_percent'],**s['mean_metric_gain_percent']})\nresults=pd.DataFrame(rows)\nresults[results.seed=='equal_average']"),
      code("results[(results.reference=='pure9')][['candidate','seed','gain_percent','metrics_better','windows_better','worst_regression_percent']]"),
      md('''## 正确性和交付

CPU/GPU 小批过拟合、遮挡目标修改不改变输入、未来后缀修改不改变训练张量/预测、第 289 步季节安全、固定权重重载、三种子均值和官方 CSV 时间轴均可审计。最初 CUDA 测试因 eval 模式反向传播失败，在任何 DEV 成绩生成之前保存原代码并修复；不是训练失败结论。

官方 CSV 包含 timestamp 与 Cell_001…Cell_217，共 289 行、218 列。提交未自动执行。'''),
      code("checks=read('runs/ssl_verification_cuda.json')\n{k:v for k,v in checks.items() if k!='environment'}"),
      code("reload=read('runs/ssl_fixed_reload_cuda.json')\nprint('重载检查数',len(reload['rows']),'完全一致',sum(r['exact'] for r in reload['rows']))\npd.DataFrame(read('runs/csv_validation.json'))[['file','rows','columns','finite_nonnegative']]"),
      md('''运行入口见 README.md。Notebook 只读实验记录，不自动训练，也不把确认区间用于参数选择。若重跑全部搜索，请使用新的实验目录，避免覆盖冻结结果。''')]
    nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
    NotebookClient(nb,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(nb,nbpath)
    print('Executed notebook:',nbpath)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['audit','build','csv']);p.add_argument('--device',default='cuda');a=p.parse_args()
    if a.mode=='audit':
        if a.device=='cuda':
            with r.Ledger():audit(a.device)
        else:audit(a.device)
    elif a.mode=='csv':export_csv()
    else:build()
