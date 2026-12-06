"""Independent metric audit and human-readable summary of the accuracy round."""
from pathlib import Path
import importlib.util,sys
import numpy as np
import pandas as pd
import joint
ROOT=joint.ROOT;PARENT=joint.PARENT;b=joint.b
spec=importlib.util.spec_from_file_location('independent_audit',PARENT/'fusion_progress_20261013/audit.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

def main():
    candidates={};recorded={};csvs={}
    for item in b.read(ROOT/'runs/confirmation.json')['results']:
        name=item['name'];candidates[name]={o:ROOT/f'runs/{"development" if o in b.DEV else "confirmation"}/{name}/{o}.npy' for o in b.ALL}
        recorded[name]=item['all_six'];csvs[name]=ROOT/f'runs/final/{name}/candidate.csv'
    foundation=PARENT/'foundation_scale_next'
    for item in b.read(foundation/'runs/confirmation.json')['results']:
        name=item['name'];candidates[name]={o:foundation/f'runs/final/{name}/{o}.npy' for o in b.ALL}
        recorded[name]=item['all_six'];csvs[name]=foundation/f'runs/final/{name}/candidate.csv'
    candidates['pure_9network_average']={o:PARENT/f'lstm_accuracy_next/runs/final/ensemble/equal_average/{o}.npy' for o in b.ALL}
    out={};data=b.Data();flat=[]
    for name,paths in candidates.items():
        result=audit.evaluate(paths);out[name]=result
        if name in recorded:
            for ref in ['current','strong']:
                np.testing.assert_allclose(result[ref]['mean_gain_percent'],recorded[name][ref]['mean_gain_percent'],atol=1e-10)
                np.testing.assert_allclose(list(result[ref]['metric_gains_percent'].values()),list(recorded[name][ref]['metric_gain_percent'].values()),atol=1e-10)
        previous=[]
        for o in b.ALL:
            old=PARENT/f'fusion_pure_bridge/runs/seed_predictions/smooth64_q45@150_g5_p0.01/equal_average/{o}.npy'
            y=data.values[o:o+289];ref=b.metrics(y,np.load(old));m=b.metrics(y,np.load(paths[o]))
            previous.append([m[k]/ref[k] for k in b.METRICS])
        r=np.array(previous)
        result['previous_four_metric_backup']={'mean_gain_percent':float(100*(1-r.mean())),
            'metric_gains_percent':dict(zip(b.METRICS,(100*(1-r.mean(0))).tolist())),
            'improved_fold_count':int((r.mean(1)<1).sum()),'improved_mean_metric_count':int((r.mean(0)<1).sum()),
            'max_single_deterioration_percent':float(max(0,100*(r.max()-1)))}
        if name in csvs:
            p=csvs[name];df=pd.read_csv(p,parse_dates=['timestamp']);a=df[data.columns].to_numpy()
            assert df.shape==(289,218) and list(df)==['timestamp',*data.columns]
            assert pd.DatetimeIndex(df.timestamp).equals(data.timestamps[1728:]) and np.isfinite(a).all() and (a>=0).all()
            result['csv']={'path':p.relative_to(PARENT).as_posix(),'sha256':b.sha(p),'rows':289,'target_columns':217}
        for ref in ['current','previous_four_metric_backup','strong']:
            r=result[ref];flat.append({'candidate':name,'reference':ref,'mean_gain_percent':r['mean_gain_percent'],
                'improved_fold_count':r['improved_fold_count'],'improved_mean_metric_count':r['improved_mean_metric_count'],
                'max_single_deterioration_percent':r['max_single_deterioration_percent'],**r['metric_gains_percent']})
    b.write(ROOT/'runs/independent_audit.json',{'results':out,'source_sha256':b.sha(__file__),'data':data.fingerprint,'historical_not_blind':True})
    pd.DataFrame(flat).to_csv(ROOT/'runs/independent_audit.csv',index=False)
    previous=b.read(PARENT/'fusion_progress_20261013/runs/aggregate_budget.json')['cumulative_hours_with_allowances']
    pure=b.read(PARENT/'lstm_accuracy_next/runs/budget.json')['charged_seconds']
    timed={n:b.read(foundation/f'runs/{n}.json')[k] for n,k in [('development_timing','total_seconds'),('confirmation_timing','total_seconds'),('replay','seconds')]}
    budget={'previous_hours':previous,'new_pure_stage_seconds':pure,'foundation_gpu_stages_seconds':timed,
        'other_checks_allowance_seconds':60.,'cumulative_hours_with_allowances':previous+(pure+sum(timed.values())+60)/3600,
        'note':'Stage wall-time accounting; CPU fusion/search and public checkpoint download are not GPU training time. Accuracy determines ranking.'}
    b.write(ROOT/'runs/aggregate_budget.json',budget)
    lines=['# 精度优先优化结果','',
        '推荐保留两个新的五指标候选：`asinh_c288_q35_mean` 追求平均收益，`asinh_c288_q35_weakest` 优先最弱指标。旧默认与旧文件保留，均未提交比赛。',
        '', '五项为 MAE、RMSE、MAPE、真实值≥30万/≥100万的 MAPE（M3/M6）。先逐区间计算误差比，再对六区间、五指标等权平均；正数为误差下降，不是准确率百分点或官方综合分。',
        '', '| 候选 | 相对本轮固定基准改善 | 五项均值改善数 | 改善区间 | 最大单项退步 | 相对上一轮四指标备选改善 |', '|---|---:|---:|---:|---:|---:|']
    for name,r in out.items():
        c=r['current'];p=r['previous_four_metric_backup']
        lines.append(f"| {name} | {c['mean_gain_percent']:+.6f}% | {c['improved_mean_metric_count']}/5 | {c['improved_fold_count']}/6 | {c['max_single_deterioration_percent']:.6f}% | {p['mean_gain_percent']:+.6f}% |")
    lines+=['','固定基准为 `log_quantile40_l15_n150_joint5` seed42；上一轮四指标备选为 `q45_three_seed_equal_average`。不同参照不能混称“原方案”。下列细表以本轮固定基准为参照。','',
        '| 候选 | MAE | RMSE | MAPE | M3 | M6 |','|---|---:|---:|---:|---:|---:|']
    for name,r in out.items():lines.append('| '+name+' | '+' | '.join(f'{x:+.6f}%' for x in r['current']['metric_gains_percent'].values())+' |')
    lines+=['','## 改了什么','',
        '- 纯 LSTM：24结构×4检查点，比较历史相关小区、多尺度编码、分位数/分布头、季节残差与短期锚定。三结构的冻结组合用三个种子复训；没有外部预测或预训练权重。相对旧纯三种子平均改善1.363606%，但对固定融合基准仍差4.442839%。M3退步和局部大误差保留记录。',
        '- 融合：36组历史残差树特征/目标/容量。低秩和动态残差平均有收益，但确认后仅2—3项均值改善，没有升级默认。',
        '- 联合：27组小型组合。按已知预测步长分前中后段使用纯LSTM，四项改善、6/6区间均值改善，可保留为备用。',
        '- 基础模型：3种输入尺度×2种历史长度×3个分位数×2种组合目标，共36组。冻结结果均使用可见最近288点的 asinh 变换、35%分位数，逆变换后加入当前融合。asinh尺度只取该起点之前的各小区均值。当前预测负载决定5组平滑权重，允许小幅校准；不按未来真实值选模型。',
        '', '## 复现与检查','',
        '基础模型代码与协议见 `../foundation_scale_next/`。Chronos公开权重固定到commit，config/safetensors哈希与原工程一致，隔离安装依赖。这条属于预训练融合路线；不计为纯LSTM创新。',
        '固定确认之后没有再改系数。根节点重新加载所有预测，用规范函数及独立NumPy公式复算；基础模型跨进程重新加载，在576/1008/1728三个起点的预测完全一致。CSV均为289行、217目标列加timestamp，时间、列序、有限性、非负性通过。',
        '', '```bash','python finish.py','python build_notebook.py',
        'python predict.py --candidate pure_g3_p0.1 --out rebuilt_joint.csv','```','',
        '最后一条从哈希验证的上游预测重建联合文件；原始数据/权重推理入口分别在纯LSTM、残差树和基础模型目录。不要把此缓存重建耗时当成完整基础模型推理耗时。',
        '', '## 结论边界','',
        '所有历史窗口都已反复查看，且部分重叠。本轮先开发冻结再确认，但并非全新盲测，也不能把六个窗口当六份独立统计证据。五项均值改善不等于每折五项都改善。隐藏测试成绩未知；这些结果尚不能称“大幅提升”。',
        '只有六天公开训练数据，预测跨度超过一天。增加网络容量、训练时长或算力不会增加独立日期样本；本轮96个纯结构/检查点只有1个单结构在开发平均上优于旧纯三种子，说明盲目加大模型容易过拟合。',
        '',f"保守GPU阶段累计约 {budget['cumulative_hours_with_allowances']:.3f} 小时（含既有轮次及检查余量）；本轮不以耗时排名。",'',
        '## 先看哪些文件','',
        '- `runs/independent_audit.csv`：各参照、五指标及区间统计。',
        '- `output/jupyter-notebook/accuracy-review.ipynb`：已执行教学 Notebook。',
        '- `../foundation_scale_next/runs/final/asinh_c288_q35_mean/candidate.csv`：平均收益较高的新五指标候选。',
        '- `../foundation_scale_next/runs/final/asinh_c288_q35_weakest/candidate.csv`：更重视最弱指标的候选。',
        '- `../lstm_accuracy_next/README.md`：纯LSTM的训练、种子、失败实验与重建命令。',
        '', '机制与官方接口：[Chronos-2模型说明](https://huggingface.co/amazon/chronos-2)、[官方实现](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py)。输入变换与有界组合是本项目的实验假设，官方来源没有保证其效果。','']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(pd.DataFrame(flat).round(6).to_string(index=False))

if __name__=='__main__':main()
