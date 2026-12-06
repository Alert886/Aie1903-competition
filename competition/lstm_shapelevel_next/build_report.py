"""Report every frozen outcome; never select from confirmation results."""
import numpy as np
import pandas as pd
import nbformat
from shapelevel import ROOT,Data,read_json,write_json,sha
from evaluate_shape import KEYS,DEV,CONF

def main():
    frozen=read_json(ROOT/'runs/frozen.json');rows=read_json(ROOT/'runs/stability.json');screen=read_json(ROOT/'runs/screening.json');control=read_json(ROOT/'runs/matched_controls.json')
    out=ROOT/'reports';out.mkdir(exist_ok=True);summary=[];folds=[]
    for r in rows:
        summary.append({'id':r['id'],'name':r['name'],'seed':r['seed'],'gain_vs_previous_nine_percent':100*(1-r['mean_ratio']),
            'gain_vs_old_three_percent':100*(1-r['reference_mean_ratios']['old_three']),
            'gain_vs_old_single_percent':100*(1-r['reference_mean_ratios']['old_single']),
            'gap_to_current_joint_percent':100*(r['reference_mean_ratios']['current_fusion']-1),
            'metric_gains_percent':{k:100*(1-v) for k,v in r['metric_mean_ratios'].items()},
            'five_means_improved':r['five_mean_improved'],'improved_folds':r['improved_folds'],'worst_deterioration_percent':100*max(0,r['worst_ratio']-1)})
        for f in r['folds']:folds.append({'id':r['id'],'seed':r['seed'],'origin':f['origin'],'mean_gain_percent':100*(1-f['mean_ratio']),'wins':f['wins'],**{k:100*(1-v) for k,v in f['ratios'].items()}})
    pd.DataFrame(folds).to_csv(out/'metric_gains.csv',index=False)
    pd.DataFrame([{'name':r['name'],'anchor':r['config']['anchor'],'expert':r['config']['expert'],'smoothing':r['config']['smoothing'],'steps':r['steps'],'mean_gain_percent':100*(1-r['mean_ratio']),'five_means_improved':r['five_mean_improved'],'improved_folds':r['improved_folds'],**{k:100*(1-v) for k,v in r['metric_mean_ratios'].items()}} for r in screen]).to_csv(out/'development_all.csv',index=False)
    sliced=[];data=Data()
    for candidate in frozen['selected']:
        for o in DEV+CONF:
            y=data.values[o:o+289];p=np.load(ROOT/f'runs/final/{candidate["id"]}/equal_average/{o}.npy');before=np.load(ROOT.parent/f'lstm_accuracy_next/runs/final/ensemble/equal_average/{o}.npy')
            h=np.broadcast_to(np.arange(289)[:,None],y.shape)
            for name,mask in [('first96',h<96),('middle96',(h>=96)&(h<192)),('last97',h>=192),('low_flow',y<3e5),('middle_flow',(y>=3e5)&(y<1e6)),('high_flow',y>=1e6)]:
                target=y[mask];e=p[mask]-target;b=before[mask]-target
                new=[abs(e).mean(),np.sqrt(np.square(e).mean()),np.mean(abs(e)/target)];old=[abs(b).mean(),np.sqrt(np.square(b).mean()),np.mean(abs(b)/target)]
                sliced.append({'id':candidate['id'],'origin':o,'slice':name,'bias_percent':float(100*np.mean(e/target)),'previous_bias_percent':float(100*np.mean(b/target)),**{k:100*(1-a/b) for k,a,b in zip(['MAE_gain','RMSE_gain','MAPE_gain'],new,old)}})
    pd.DataFrame(sliced).to_csv(out/'slices.csv',index=False)
    pd.DataFrame([{'id':r['id'],'seed':r['seed'],'control':r['control'],'same_recipe':r['same_recipe'],'mean_gain_percent':100*(1-r['mean_ratio']),'improved_folds':r['improved_folds'],**{k:100*(1-v) for k,v in r['metric_mean_ratios'].items()}} for r in control]).to_csv(out/'matched_controls.csv',index=False)
    result={'selected':[r['name'] for r in frozen['selected']],'results':summary,'data_fingerprint':data.fingerprint,'gpu_stage_hours':read_json(ROOT/'runs/budget.json')['charged_seconds']/3600,
        'development_positive_checkpoints':sum(r['mean_ratio']<1 for r in screen),'development_five_mean_checkpoints':sum(r['five_mean_improved'] for r in screen),
        'matched_controls':control,'all_history_exposed':True,'confirmation_reselection':False,'automatic_submission':False}
    write_json(ROOT/'runs/summary.json',result)
    refs=[ROOT.parent/'lstm_pure_next/pure_lstm.py',ROOT.parent/'lstm_scratch/lstm_lab/core.py']
    for o in DEV+CONF:
        refs += [ROOT.parent/f'lstm_robust/runs/steps/log_metric25/seed{s}/{o}/prediction0300.npy' for s in [42,1903,2026]]
        refs += [ROOT.parent/f'lstm_accuracy_next/runs/final/ensemble/equal_average/{o}.npy',ROOT.parent/f'accuracy_shape_next/runs/joint_final/all_g5_weakest/{o}.npy']
    write_json(ROOT/'runs/reference_manifest.json',{str(p.relative_to(ROOT.parent)).replace('\\','/'):sha(p) for p in refs})
    means=[r for r in summary if r['seed']=='equal_average']
    conclusion='本轮两个固定候选均未超过旧纯九网络，保留完整失败记录，不替换纯模型主方案。' if all(r['gain_vs_previous_nine_percent']<=0 for r in means) else '固定候选的收益及单项取舍如下；是否替换需同时考虑区间稳定性与隐藏测试。'
    table='\n'.join('|'+ '|'.join([r['id'],r['name'],f"{r['gain_vs_previous_nine_percent']:+.4f}%",f"{r['improved_folds']}/6",str(r['five_means_improved']),f"{r['gap_to_current_joint_percent']:+.4f}%"])+'|' for r in means)
    metric_table='\n'.join('|'+ '|'.join([r['id']]+[f"{r['metric_gains_percent'][k]:+.4f}%" for k in KEYS])+'|' for r in means)
    text=f'''# 纯模型：日形状、水平与峰值双LSTM

从随机权重训练，只使用比赛原始 CSV。复用标准数据读取/评分组件，不使用旧模型权重、外部模型预测或蒸馏。旧纯主基准仍是 `lstm_accuracy_next` 九网络；midband 没有替换它。当前融合只做独立评估。

**结论：{conclusion}**

## 固定方案与结果

18结构 = 3水平锚点 × 3专家组合 × 2日形状平滑宽度。检查点100/250/500/1000，DEV720/864/1008选择最多两个结构后冻结；不根据CONF576/1152/1439重新选结构、步数或种子。随后先补固定结构三种子DEV平均供根联合登记，再进行CONF；种子42/1903/2026等权平均，不能挑最佳seed。所有历史已曝光且部分重叠，不是盲测。

正数为误差改善；对强融合“差距”的正数则表示纯模型较差。以下均为六区间五指标相对误差比的平均变化。

|候选|固定配方|比旧纯九网络改善|改善区间|五项均值全改善|对当前联合强融合差距|
|---|---|---:|---:|---|---:|
{table}

|候选|MAE|RMSE|MAPE|M3|M6|
|---|---:|---:|---:|---:|---:|
{metric_table}

开发矩阵72个结构/检查点中，{result['development_positive_checkpoints']}个综合平均改善，{result['development_five_mean_checkpoints']}个五项均值全改善。全部失败保留在 `reports/development_all.csv`，三种子逐折结果在 `reports/metric_gains.csv`。候选编号完全由DEV冻结顺序决定，报告不按CONF改名或替换主候选。每个候选还与同锚点、平滑、步数、种子的log-only模型作匹配对照，结果在 `reports/matched_controls.csv`；选中本来就是log-only时，对照为自身。

## 机制及因果边界

每个训练/预测窗口只取起点之前最多5个完整288点日块。先对 log1p 流量逐日去均值，按0.5的日间衰减平均日形状；平滑只在这个可见日形状内部循环，宽度1或13。水平锚点分别为最近一天均值、去季节后最近24点均值、两者各半。第289步仅重复历史首相位，不读取起点及之后的流量。

慢LSTM读取12点平均序列，输出25个插值水平结点；快LSTM读取6点patch，输出73个插值形状结点。形状分支减去其**自身预测**的均值，不使用未来真值中心化。两者分工有助于区分“全天抬高”与“局部峰谷变化”。例如过去日均值增加而形状不变时，水平支路可调整整体流量，快支路不必逐点重学整条曲线。

原始流量专家额外预测正倍数修正，训练时按该折训练前缀的小区原始均值归一化，再按训练基线误差缩放，降低大流量小区独占梯度的风险。专家组合比较log单头、50/50、可见预测基线量级门控；门控不按未来真实流量分组。训练目标固定为log pinball和官方五项归一化损失，双头另加0.25原始尺度归一化MSE；本轮没有重复midband损失权重扫描。

研究依据是 [ES-dRNN的因果季节/水平分解](https://arxiv.org/abs/2112.02663)、[N-HiTS的多分辨率与插值设计](https://arxiv.org/abs/2201.12886)，并查阅 [ES-RNN作者代码](https://github.com/slaweks17/ES_RNN)。这里自行实现不同的双LSTM，只借鉴设计原则，不是论文完整复现，也不声称发明新算法。

## 文件与复现

- `protocol.json`、`runs/registration.json`、`runs/frozen.json`：预登记、源代码/数据哈希、DEV选择。
- `runs/dev_seed_coordination.json`、`runs/dev_seed_metadata.json`：固定结构三seed DEV平均交接，无重新选型。
- `output/jupyter-notebook/shape-level.ipynb`：执行后的分析Notebook。
- `runs/summary.json`、`reports/`：所有候选、失败、流量及跨度诊断、匹配控制。
- `runs/final/candidate0/equal_average/candidate.csv`、`candidate1/...`：固定三seed候选；seed42/1903/2026单模型CSV也保留。预测NPY覆盖全部7起点。
- `runs/models/`：随机训练权重、配置、步数、损失日志。固定权重CPU/CUDA重建通过；同seed重新训练不承诺逐位一致，见环境中的确定性设置。
- `runs/verification_cpu.json`、`runs/verification_cuda.json`、`runs/prefix_all.json`、`runs/reload.json`、`runs/cpu_validation.json`：小批量学习、遮罩外label、前缀、第289步、重载与CSV检查。
- `environment.json`、`delivery_manifest.json`：依赖和交付哈希。未知 `.!!!` 文件保留原处并排除；本轮GPU阶段计账 {result['gpu_stage_hours']:.6f} 小时。

```bash
python package.py verify
python predict_shape.py --candidate candidate0 --device cpu --output rebuilt.csv
python predict_shape.py --candidate candidate1 --device cuda --seed 42 --output rebuilt_seed42.csv
# 保留清单时先复制目录，以下检查会刷新验证日志
python checks.py --device cpu
python prefix_all.py
# 重跑已登记DEV矩阵，身份匹配的既有运行会跳过
python shapelevel.py screen
```

保留同级 `lstm_pure_next`、`lstm_scratch` 与原始数据目录。服务器目录 `/ai/aiaiai/aie1903-next-20261013/lstm_shapelevel_next`，Python 为父目录 `.venv/bin/python`。不自动提交比赛或覆盖旧候选。
'''
    (ROOT/'README.md').write_text(text,encoding='utf-8')
    path=ROOT/'output/jupyter-notebook/shape-level.ipynb';nb=nbformat.read(path,as_version=4)
    nb.cells=[nbformat.v4.new_markdown_cell('# 日形状、水平与峰值双LSTM\n纯原始数据随机训练，18结构，DEV冻结，不使用CONF选型。'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json,pandas as pd\nROOT=Path.cwd()\nif not (ROOT/'runs/summary.json').exists():ROOT=ROOT.parents[1]\nread=lambda p:json.loads((ROOT/p).read_text(encoding='utf-8'))\ns=read('runs/summary.json')\npd.DataFrame(s['results']).drop(columns=['metric_gains_percent'])"),
        nbformat.v4.new_markdown_cell('## 原理\nlog流量=可见日形状+水平。慢支路学习平滑水平，快支路学习自身均值为零的日形状修正；原始尺度专家学习峰值。分解只使用窗口起点前完整日块。未来第289步重复过去首相位。'),
        nbformat.v4.new_code_cell("read('protocol.json')"),
        nbformat.v4.new_markdown_cell('## 全部开发结果与失败\n正数表示误差改善。结构和步数先按seed42 DEV登记规则固定；三seed不用于重新选择。'),
        nbformat.v4.new_code_cell("pd.read_csv(ROOT/'reports/development_all.csv')"),
        nbformat.v4.new_code_cell("pd.read_csv(ROOT/'reports/metric_gains.csv')"),
        nbformat.v4.new_markdown_cell('## 流量、跨度与匹配log单头对照'),
        nbformat.v4.new_code_cell("pd.read_csv(ROOT/'reports/slices.csv').groupby(['id','slice']).mean(numeric_only=True)"),
        nbformat.v4.new_code_cell("pd.read_csv(ROOT/'reports/matched_controls.csv')"),
        nbformat.v4.new_markdown_cell('## 正确性与资源'),
        nbformat.v4.new_code_cell("{'cpu':read('runs/verification_cpu.json'),'prefix':read('runs/prefix_all.json'),'reload_count':len(read('runs/reload.json')['checks']),'cpu_export':read('runs/cpu_validation.json'),'gpu_hours':s['gpu_stage_hours']}")]
    nbformat.write(nb,path);print('Report ready; execute notebook separately.')

if __name__=='__main__':main()
