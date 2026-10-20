"""Prepare self-contained DEV replay inputs and result-led documentation."""
import hashlib,json,platform,shutil
from importlib.metadata import version
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
def read(n):return json.loads((ROOT/n).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=read('protocol.json');rows=read('runs/all_dev_results.json');f=read('runs/frozen.json');audit=read('runs/independent_audit.json')
    assert not f['candidates'] and audit['passed']
    replay={}
    for name in ['B','N','R','C','I']:
        for origin in p['development']:
            rel=f'{p["source_paths"][name]}/{origin}.npy';source=PROJECT/rel;assert sha(source)==p['source_prediction_sha256'][rel]
            out=ROOT/f'replay_inputs/{name}/{origin}.npy';out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,out);assert sha(out)==sha(source)
            replay[str(out.relative_to(ROOT)).replace('\\','/')]={'canonical_source':rel,'sha256':sha(out)}
    (ROOT/'replay_inputs/manifest.json').write_text(json.dumps(replay,indent=2)+'\n',encoding='utf-8')
    table=[]
    for r in rows:
        for name,v in r['comparisons'].items():
            table.append({'id':r['id'],'route':r['route'],'diagnostic_only':r['diagnostic_only'],'reference':name,'gain_percent':v['mean_gain_percent'],'improved_metrics':v['improved_metrics'],'winning_windows':v['winning_windows'],'worst_regression_percent':v['worst_metric_regression_percent'],**v['mean_metric_gain_percent']})
    (ROOT/'reports').mkdir(exist_ok=True);pd.DataFrame(table).to_csv(ROOT/'reports/all_comparisons.csv',index=False)
    best=min([r for r in rows if not r['diagnostic_only']],key=lambda r:r['comparisons']['bestpure']['mean_ratio'])
    summary={'selected':[],'decision':'Empty DEV freeze; no GPU, CONF or full-data export. Existing pure ensemble retained.',
      'best_diagnostic_id':best['id'],'best_diagnostic_comparisons':best['comparisons'],'candidate_count':6,'diagnostic_rows':10,
      'CPU_selection_seconds':f['CPU_seconds'],'GPU_seconds':0,'comparisons_verified':audit['comparisons'],'exact_array_replays':audit['exact_prediction_replays'],
      'clipped_points_total':sum(sum(r['clipped_points'].values()) for r in rows),'old_normal_new_control_rng_matched':False,
      'new_regularizer_controls_matched':True,'CONF_read':False,'official_csv_created':False,
      'interpretation':'Holding the other nine networks fixed does not rescue this normal-head regularizer: full slot replacement worsens overall, paired-difference transfer improves only three mean metrics and one DEV window.',
      'future_check_scope':'New CPU checks cover cache composition ignoring future labels and forbid nonDEV origin loads; inherited 27 matched constituent checkpoints have prior exact CUDA reload/prefix checks. No claim of a newly trained model prefix test.',
      'limits':'Historically exposed, overlapping DEV windows; post-existing-result combination hypothesis; tiny improvements are descriptive, not significant generalization evidence.'}
    (ROOT/'runs/delivery_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    env={'python':platform.python_version(),'packages':{n:version(n) for n in ['numpy','pandas','nbformat','nbclient','matplotlib']}}
    (ROOT/'environment.json').write_text(json.dumps(env,indent=2)+'\n',encoding='utf-8')
    lines=['# 纯LSTM：normal成员替换与配对差分', '',
     '**本轮空冻结，保留原纯模型。没有GPU训练、CONF评分或正式候选CSV。**', '',
     '固定其他成员后，normal完整替换使平均相对误差退步0.072948%；严格配对差分仅改善0.001710%，且只有3项指标均值和1/3窗口改善，未达至少4项及多数窗口要求。这表明上一轮淘汰并不只是“单成员对丰富组合不公平”造成；当前正则修正仍不能稳定改善原组合。', '',
     '## 实际成员与匹配控制', '',
     '当前bestpure是12网络：0.075×point@1000＋0.15×mq@1000＋0.525×normal@100＋0.25×recent_log_s13@250。每个家族均为种子42/1903/2026的预测等权平均。旧normal记为N，完整已保存组合记为B。', '',
     '新R=orthogonal0.3/100、C=none/100、I=isotropic0.3/100均来自上一轮，三种子均值。R/C/I逐种子同起点初始参数、采样表与缓存hash严格匹配；旧N与新C则只配方/数据/种子编号/步数一致，采样及dropout流不同。因此不能把R替换N的收益全部归因正则。', '',
     'A类为normal槽位替换：`B+0.525α(R−N)`，其余成员权重保持。D类为配对差分迁移：`max(0,B+0.525α(R−C))`，含负C系数，属于纯模型差分修正而不是凸集成。α固定0.25/0.5/1；另有B、A_C、A_I、D_I共10个诊断行。所有实际输出均无需触发裁剪。', '',
     '## 六个固定候选', '',
     '| 候选 | 相对bestpure改善% | 改善均值数 | 胜出窗口 | 最差退步% |',
     '|---|---:|---:|---:|---:|']
    for r in rows:
        if r['diagnostic_only']:continue
        x=r['comparisons']['bestpure'];lines.append(f"| {r['id']} | {x['mean_gain_percent']:+.6f} | {x['improved_metrics']}/5 | {x['winning_windows']}/3 | {x['worst_metric_regression_percent']:.6f} |")
    lines += ['',
     '正数表示误差下降。D_R_a1p0的MAE/RMSE/M6分别改善0.044968%/0.091559%/0.030669%，MAPE/M3分别退步0.144095%/0.014554%。完整A替换相对匹配A_C仅改善0.000870%，并没有消除对原组合的总体退步。全部16行×4参照在`reports/all_comparisons.csv`，单成员诊断在`runs/standalone_diagnostics.json`。', '',
     '主门槛固定为：至少4项均值改善、整体下降、至少2/3窗改善、最差单窗指标退步≤2%，数值容差1e−8；5项优先。A类还须胜过同α匹配A_C的整体及多数窗口，并守2%护栏。最多冻结1项；本轮全部未通过，不根据CONF重新选择α。', '',
     '## 先看与运行', '',
     '- `output/jupyter-notebook/member-replacement.ipynb`：已执行的成员说明、候选/控制比较及逐指标图。',
     '- `protocol.json`、`runs/registration.json`、`runs/frozen.json`：完整固定协议、输入/源码hash、空冻结。',
     '- `research/member_lineage.json`：12网络重建、旧/新随机流区别、63份DEV权重及185文件查重。',
     '- `runs/cpu_checks.json`、`runs/independent_audit.json`：48个CPU配方检查、72组指标比较和48数组复算。', '',
     '仅用本目录和NumPy重放已保存的开发预测，无需GPU、权重或旧目录：', '',
     '```bash',
     'python -B predict_frozen.py --id D_R_a1p0 --origin 720 --output /new/path/dev720.npy',
     '```', '',
     '该ID只是失败实验的开发回放，不是已入选方案。输出必须是新文件；入口禁止CONF和1728。`replay_inputs/`保存15份最小来源数组并按原来源SHA核验。', '',
     '完整独立指标审计需要原CSV及协议中锁定的旧DEV来源/元数据/权重；放回原项目目录结构后运行：', '',
     '```bash',
     'python -B audit.py',
     'python -B checks.py',
     'python -B make_notebook.py',
     '```', '',
     '不要再次运行`register`或覆盖本目录的`select`结果。`trial.py select`以已经冻结的代码和来源计算固定16行；若要从头复算，应复制到新镜像，仅保留协议、注册、输入和CPU检查，不带runs/frozen.json或评分输出。', '',
     '## 边界与成本', '',
     f"CPU固定评分{f['CPU_seconds']:.3f}秒，新增GPU成本为0。新检查仅证明缓存组合不读取未来标签/未来其他小区数据，不能替代新训练模型的前缀检验；本轮继承的27个R/C/I权重已在上轮通过CUDA重载和未来替换。", '',
     'DEV窗口720/864/1008重叠且历史已曝光；这是看到单成员结果后登记的组合研究，不是独立盲测。微小改善不能解释为统计显著或隐藏测试收益。训练与筛选只使用纯模型来源，未读取外部融合预测。旧目录未改，没有自动提交比赛或发布GitHub。','']
    (ROOT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print({'selected':[],'minimal_replay_arrays':len(replay),'comparisons':len(table),'GPU_seconds':0})
if __name__=='__main__':main()
