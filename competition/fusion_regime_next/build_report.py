"""Summarize all fixed results without refitting or selecting on confirmation."""
import time
from pathlib import Path
import regime_run as r

def main():
    f=r.read(r.ROOT/'runs/frozen.json');c=r.read(r.ROOT/'runs/confirmation.json');screen=r.read(r.ROOT/'runs/screen_with_controls.json')
    names=[x['name'] for x in f['selected']];lines=['# 可见历史状态门控融合','','本轮唯一主要参考是 `accuracy_shape_next/runs/joint_final/all_g5_weakest`，不是更早的 asinh 或 q15。正数为误差下降；平均分先逐折计算五个误差比再平均，不是比赛官方综合分。','','全部历史区间已多次曝光且重叠。各模型输入特征只读起点之前，但本层共同权重由三DEV标签拟合；不能把较早CONF解释为时间顺序上的独立盲测。本轮没有根据CONF改权重或重新选种子。','','## 冻结候选','','|候选|DEV平均|CONF平均|六折平均|五项均值改善数|改善区间数|最差单项退步|','|---|---:|---:|---:|---:|---:|---:|']
    for x in c['results']:
        a=x['all_six'];lines.append(f'|{x["name"]}|{x["development"]["mean_gain_percent"]:+.6f}%|{x["confirmation"]["mean_gain_percent"]:+.6f}%|{a["mean_gain_percent"]:+.6f}%|{a["mean_metric_wins"]}/5|{a["improved_folds"]}/6|{a["worst_single_deterioration_percent"]:.6f}%|')
    for x in c['results']:
        lines += ['',f'### {x["name"]}','','|指标|六折平均改善|','|---|---:|']
        for k,v in x['all_six']['metric_gain_percent'].items():lines.append(f'|{k}|{v:+.9f}%|')
        lines += ['','|起点|平均改善|改善项数|','|---|---:|---:|']
        for fold in x['all_six']['folds']:lines.append(f'|{fold["origin"]}|{fold["mean_gain_percent"]:+.6f}%|{fold["metric_wins"]}/5|')
        control=x['matched_control_all_six'];gain=x['all_six']['mean_gain_percent']-control['mean_gain_percent']
        lines += ['',f'匹配纯校准对照六折平均改善 {control["mean_gain_percent"]:+.6f}%，此组合相对该对照多 {gain:+.6f} 个百分点。','','|固定成员种子|平均改善|五项均值改善数|改善区间数|','|---|---:|---:|---:|']
        for seed,v in x['sensitivity'].items():
            a=v['all_six'];lines.append(f'|{seed}|{a["mean_gain_percent"]:+.6f}%|{a["mean_metric_wins"]}/5|{a["improved_folds"]}/6|')
        lines += ['',f'CSV SHA256：`{x["csv_sha256"]}`。']
    lines += ['','## 实验机制与出处','','48个配方 = 3成员组（匹配校准、纯三架构、多样性8专家）×4状态门控×2目标×2正则。四个门控用近期相对同钟点水平、近期增量波动比、前一天周期相关性、固定专家分歧；所有阈值预先固定，三软档，无未来真流量路由。总专家权重≤0.35；两类校准系数各±1.5%，合计最多±3%。每个专家相对参考先裁剪至1/1.5–1.5倍。','','所有成员组共享完全相同的5负载+3状态校准，因而可以区分专家互补和简单校准。最小收益目标努力为五指标留下余量；均值目标保证DEV每项最少0.002%改善。仅在DEV选出最高平均和最高最弱指标收益两个不同预测，冻结后才看其余起点。全部48实验保留。','','[RevIN官方实现](https://github.com/ts-kim/RevIN)讨论均值、方差变化，启发本轮历史水平/波动特征；没有重写或声称复现RevIN网络。[TAFAS论文官方仓库](https://github.com/kimanki/TAFAS)的门控校准启发有界修正，但其部分已揭示目标适应不适用本竞赛整段预测，本轮不使用这一机制。[2026年成熟真值适应协议论文](https://arxiv.org/abs/2605.17250)强调适应时的数据可用边界；本轮所有历史统计严格截止预测起点。','','旧dynamic/lowrank树已用过历史残差，本轮复用其固定预测作为专家；新增的是当前强联合基准上的少参数状态组合，无新基础模型训练。','','## 运行与记录','','```powershell','python regime_run.py audit','python independent_audit.py','python predict_regime.py --candidate 0 --origin 1728 --seed mean --output reconstructed.csv','```','','`predict_regime.py`可在CPU从既有专家预测缓存重建本层组合，核对相对路径和哈希。它不重新执行所有基础网络权重。完整复现实验需在新的空结果目录依次 register、verify、search、freeze、confirm；禁止覆盖本轮冻结文件。','','主要文件：','','- `protocol.json`、`environment.json`：预登记、依赖与论文出处。','- `inputs_development.json`、`inputs_confirmation.json`：分阶段缓存来源绑定。','- `runs/screen_with_controls.json`：全部48实验、匹配校准收益。','- `runs/frozen.json`、`runs/handoff_development.json`：固定系数、DEV路径和哈希。','- `runs/confirmation.json`、`runs/delivery_summary.json`：全部复验与敏感性结果。','- `runs/final/<候选>/candidate.csv`：289行、217预测列加正确timestamp。','- `runs/verification_development.json`、`runs/rebuild_audit.json`、`runs/independent_audit.json`：前缀不变、第289步、独立指标、历史窗口、重建与CSV检查。','','主结果使用各随机专家的三种子均值。敏感性替换专家为种子42/1903/2026，同时保持当前参考和门控计算所用的均值面板固定，不重新拟合路由。equal_average再平均三个组合输出，可能因裁剪次序与主结果稍有不同；均只作诊断。未知 `.!!!*` 文件保留并排除清单，没有打开内容，也未提交比赛或上传GitHub。']
    (r.ROOT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    failures=[]
    for x in screen:
        d=x['development'];failures.append({'name':x['name'],'selected':x['name'] in names,'optimizer_success':x['optimizer_success'],
            'min_constraint':x['min_constraint'],'mean_gain_percent':d['mean_gain_percent'],'minimum_metric_mean_gain_percent':d['minimum_metric_mean_gain_percent'],
            'improved_folds':d['improved_folds'],'reason':'frozen' if x['name'] in names else 'not selected by fixed DEV rank/eligibility; no CONF evaluation'})
    r.write(r.ROOT/'runs/all_trials.json',failures)
    r.write(r.ROOT/'runs/delivery_summary.json',{'current_reference':r.CURRENT,'frozen_sha256':r.sha(r.ROOT/'runs/frozen.json'),
        'results':c['results'],'all_trials':48,'historical_exploratory':True,'independent_holdout':False,'gpu_used':False})
    files={p.relative_to(r.ROOT).as_posix():r.sha(p) for p in r.ROOT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json' and '__pycache__' not in p.parts and not any(x.startswith('.!!!') for x in p.parts)}
    r.write(r.ROOT/'delivery_manifest.json',{'files':files,'excluded_prefix':'.!!!','created_epoch':time.time()})
    print('README, full trial ledger, sealed summary and delivery manifest generated; no score disclosure.')

if __name__=='__main__':main()
