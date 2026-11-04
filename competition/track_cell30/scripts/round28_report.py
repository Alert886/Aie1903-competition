"""Summarize all bounded residual experiments, including rejected diagnostic gains."""
from round28_residual import *

def main():
    d=Data();aa=load_all();rows=[]
    for branch in ['', 'agreement']:
        screen=read(OUT/branch/'screen.json');assert screen['complete']
        rows.extend(dict(branch=branch or 'initial',**r) for r in screen['rows'])
    qualified=[r for r in rows if r['promoted']]
    best=max(rows,key=lambda r:r['direct']['comparison']['gain_percent'])
    initial=next(r for r in rows if r['name']=='history_cap0.05_l20.01')
    diagnostics=[]
    for r in [initial,best]:
        folder=OUT/('' if r['branch']=='initial' else r['branch'])/'runs'/r['name'];folds=[]
        for o in ORIGINS:
            b=aa[o]['b'];p=np.load(folder/f'direct/prediction_{o}.npy');y=d.values[o:o+289];correction=p-b;changed=abs(correction)>1e-6
            selected=y[changed];mid=(selected>=3e5)&(selected<1e6)
            folds.append(dict(origin=o,changed_points=int(changed.sum()),true_middle_share=float(mid.mean()) if len(mid) else None,
                mean_absolute_relative_change=float(np.mean(abs(correction)/np.maximum(b,1))),
                max_absolute_relative_change=float(np.max(abs(correction)/np.maximum(b,1)))))
        diagnostics.append(dict(name=r['name'],folds=folds))
    write(OUT/'comparison.json',dict(rows=rows,qualified=[r['name'] for r in qualified],reference='Round11',
        diagnostic_best=best['name'],diagnostics=diagnostics,automatic_submission=False))
    exported=[]
    if qualified:
        winner=max(qualified,key=lambda r:r['guarded']['comparison']['gain_percent'])
        branch='' if winner['branch']=='initial' else winner['branch']
        p=np.load(OUT/branch/f'runs/{winner["name"]}/guarded/prediction_1728.npy')
        (OUT/'submissions').mkdir(exist_ok=True);path=OUT/'submissions/cell30_R28_BOUNDED_RESIDUAL.csv';csv(d,p,path);exported.append(path.name)
    write(OUT/'decision.json',dict(qualified=[r['name'] for r in qualified],exported_csvs=exported,
        recommendation='Round11' if not qualified else winner['name'],automatic_submission=False))
    lines=['# Cell30 Round28：有界中段残差修正','',
        '**本轮无合格新综合方案，保留Round11；没有向比赛门户提交，也没有新推荐CSV。**' if not qualified else '**已生成合格候选，未提交。**','',
        '原融合预测保持固定。本轮在本机完成20组小模型配置、500次全量成熟历史拟合及500次内部训练拟合，参数仅2/4/8维；无需GPU或重训基础大模型。两个阶段优化累计约%.1f秒（不含验证、报告和归档）。'%sum(r['seconds'] for r in rows),'',
        '## 方法与防过拟合','',
        '- 第一阶段12组：水平/历史/曲线特征，2%或5%单点幅度上限，L2=0.01或0.1。预测在30万至100万时充分允许修正，向两侧平滑收缩。',
        '- 第二阶段8组：历史同钟点±30分钟的可见数据也需支持中段；另比较仅在预测30万至100万内生效的窄带。加入低、高流量三项误差保护。此阶段根据第一阶段结果提出，不是预先独立验证。',
        '- 每个预测起点只训练此前已成熟的标签；重叠时间逆频率加权；五组小区交叉留出。最后三分之一成熟时间用于部署检查。不通过就保持原预测。',
        '- 576、720两个早期起点不足288个成熟时间点，修正固定为零；四个后期区间需要全部改善才能满足六折多数区间改善。',
        '- `direct`是省略时间部署检查的消融，只用于诊断。`guarded`才允许晋级，还须保护两个Masked指标和真实中段，去掉任一折后仍满足改善要求。','',
        '## 关键结果','',
        '第一阶段代表history_cap0.05_l20.01：真实中段MAE/RMSE/MAPE分别改善0.1817%/0.1801%/0.1172%，但低段MAE退步0.8007%、高段MAE退步0.0246%。它修改的点中仅35.1%至37.3%是真中段，说明推断流量段与真实流量段仍错位。','',
        f"第二阶段描述性综合最好的direct分支为`{best['name']}`。它四项改善、四折综合改善，但中段MAE/RMSE/MAPE分别退步0.0315%/0.0216%/0.0175%，内部部署检查全部拒绝，不能作为合格结果。",'',
        '|指标|该诊断分支历史改善|','|---|---:|']
    lines.extend('|%s|%+.6f%%|'%(k,best['direct']['comparison']['metric_gains'][k]) for k in KEYS)
    lines+=['','综合改善：%.6f%%。该数值既不是官方成绩，也没有通过本轮防过拟合验收。'%best['direct']['comparison']['gain_percent'],'',
        '## 全部配置','',
        '正数表示误差下降。改善区间是六折综合相对误差下降的区间数；两个早期回退区间不能算赢。','',
        '|配置|direct综合改善|direct指标/区间|guarded综合改善|guarded指标/区间|合格|','|---|---:|---|---:|---|---|']
    for r in rows:
        a=r['direct']['comparison'];b=r['guarded']['comparison']
        lines.append('|%s|%+.6f%%|%d/5，%d/6|%+.6f%%|%d/5，%d/6|%s|'%(r['name'],a['gain_percent'],a['metric_wins'],a['fold_wins'],b['gain_percent'],b['metric_wins'],b['fold_wins'],r['promoted']))
    lines+=['','## 解释与限制','',
        '中段保护不等于把预测在中段的点统一抬高或压低：真实低流量被预测偏高、真实高流量被预测偏低时，两者需要相反修正。历史一致性减少了误修，但剩下的可迁移方向很弱。对中段增加损失权重能换来中段收益，却不能自动保证外围不受损。','',
        '第二阶段的无额外中段权重分支能使四项均值下降，却以中段轻微退步为代价。提高权重后的方案仍缺乏跨区间一致性。因此本轮不通过放松保护、跳过时间检查或只挑好看的区间来晋级。','',
        '这些历史区间已经反复用于前序研究，且有重叠；六折不是六个独立样本。继承的Round11预测是冻结输入，本轮检查只证明新增残差层的数据隔离，不是对原融合的全链路重新训练审计。未来仍需新标签/正式隐藏测试才能确认泛化，当前没有新历史可用。','',
        '## 复现','',
        '解压发布归档后，在根目录安装`round28_cell30_20261103/requirements.txt`中的依赖。无需torch、GPU、SSH或比赛账户。','',
        '```text','python portal_routes_20261031/round28_residual.py','python portal_routes_20261031/round28_agreement.py','python portal_routes_20261031/round28_report.py','python portal_routes_20261031/round28_verify.py','```','',
        '前两个脚本复用已完成配置。如需独立重训，将归档解压到另一目录，在那个新目录移走两个`runs`目录后执行。不要覆盖原研究目录。',
        '参数和全量结果位于各`runs/<配置>/models_<起点>.json`、`result.json`；预测数组在发布归档，Git仅存代码、模型参数和结果记录。`verification.json`记录280份预测重放、幅度限制、未来标签/小区隔离、第289步历史索引以及指标梯度检查。','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'requirements.txt').write_text(f'numpy=={np.__version__}\npandas=={pd.__version__}\nscipy=={scipy.__version__}\n',encoding='utf-8')
    print('REPORT28',len(rows),'qualified',len(qualified),'diagnostic_best',best['name'],flush=True)

if __name__=='__main__':main()
