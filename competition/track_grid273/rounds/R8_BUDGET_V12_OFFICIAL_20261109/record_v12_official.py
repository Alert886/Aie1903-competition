"""Record user-provided official scores; no hidden targets or new training."""
import hashlib,json,shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
NAMES=['MAE','RMSE','MAPE','MAPE_ge_10000','MAPE_ge_100000']
SCORES=[128996.4972,563403.6921,175.8204,50.1830,41.2615]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(name,x):(ROOT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
def main():
    path=Path('E:/aie1903/grid273_R70_R8_BUDGET_FUSION_V12.csv')
    assert sha(path)=='e90a1559256c2f50e3aa20d201679b7056cd142414bcdc5bbaa03d4d230ebd46'
    image=Path('C:/Users/张家辉/AppData/Local/Temp/codex-clipboard-50254a15-29f0-426f-ad6e-029e7a78abdc.png')
    shutil.copyfile(image,ROOT/'V12_OFFICIAL_SCREENSHOT_20261109.png')
    inputs=json.loads((ROOT/'inputs/scored_files.json').read_text());r70=next(r['metrics'] for r in inputs if r['name']=='R70');v5=next(r['metrics'] for r in inputs if r['name']=='V5')
    index=lambda m:sum(x/s for x,s in zip(m,r70))/5
    compare={}
    for row in inputs:
        b=row['metrics'];d=[100*(v/u-1) for v,u in zip(SCORES,b)]
        compare[row['name']]=dict(relative_error_change_pct=dict(zip(NAMES,d)),metrics_improved=sum(v<u for v,u in zip(SCORES,b)),fixed_r70_mean_error_reduction_pct=100*(1-index(SCORES)/index(b)))
    record=dict(version='V12',filename=path.name,sha256=sha(path),submitted_at='2026-11-09 01:11:16',timezone='Asia/Shanghai',
        submission_id='4adccd8c-e188-47eb-ad89-eaad18e421f4',scoring_version='aie1903-pdf-1',metrics=dict(zip(NAMES,SCORES)),
        fixed_r70_normalized_mean_error=index(SCORES),source='User-provided official submission screenshot',source_image_sha256=sha(image),
        file_identity_note='Matched by uploaded filename and local candidate identity; the portal screenshot does not expose uploaded file SHA256.',
        comparisons=compare,official_feedback_observed=True,agent_submitted=False,agent_final_selection=False,independent_validation=False,
        training_provenance='Same V12 generated before feedback: reused formal R8/V5 forecasts and reselected fusion coefficients after 3 historical R8 GPU trainings; 40 new GPU tree runs were rejected. No new training after this score.')
    write('V12_OFFICIAL_FEEDBACK_20261109.json',record)
    old=json.loads(Path('E:/aie1903/grid273_micro_fusion_20261106/competition_official_history_20261107.json').read_text())['grid273']['records']
    assert not any(r['version']=='V12' for r in old);rows=old+[record];ranking=sorted(rows,key=lambda x:x['fixed_r70_normalized_mean_error'])
    assert ranking[0]['version']=='V12'
    write('GRID273_OFFICIAL_HISTORY_20261109.json',dict(timezone='Asia/Shanghai',scoring_version='aie1903-pdf-1',records=rows,ranking_by_fixed_r70_mean=[dict(version=r['version'],index=r['fixed_r70_normalized_mean_error']) for r in ranking],comparison_scope='11 recorded same-file submissions, not the official overall leaderboard',v6_official_result=None))
    independent=json.loads((ROOT/'V12_INDEPENDENT_VERIFICATION.json').read_text());upper=independent['conditional_official_mae_rmse_upper'];assert all(v<=u for v,u in zip(SCORES[:2],upper))
    verify=dict(passed=True,candidate_sha256=sha(path),official_scores=SCORES,mae_rmse_conditional_upper=upper,both_observed_scores_within_bounds=True,
        fixed_r70_index=index(SCORES),v5_index=index(v5),reduction_vs_v5_pct=compare['V5']['fixed_r70_mean_error_reduction_pct'],
        best_in_11_recorded_files_under_predeclared_fixed_r70_mean=True,not_official_total_rank=True,v6_unsubmitted=True)
    write('V12_OFFICIAL_VERIFICATION_20261109.json',verify)
    changes=compare['V5']['relative_error_change_pct'];table='\n'.join('| '+n+' | '+f'{b:.4f} | {v:.4f} | {changes[n]:+.6f}% |' for n,b,v in zip(NAMES,v5,SCORES))
    release='https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-v12-official-20261109'
    report='''# Grid273 V12官网实测（2026-11-09）

`grid273_R70_R8_BUDGET_FUSION_V12.csv` 于01:11:16（Asia/Shanghai）评分，编号 `4adccd8c-e188-47eb-ad89-eaad18e421f4`，评分器 `aie1903-pdf-1`。五项来自同一份提交，依据用户提供的评分截图。

| 指标 | V5官网 | V12官网 | 误差相对变化 |
|---|---:|---:|---:|
'''+table+f'''

按此前固定R70五项归一化等权均值，误差由{index(v5):.12f}降至{index(SCORES):.12f}，下降 **{compare['V5']['fixed_r70_mean_error_reduction_pct']:.6f}%**。在目前记录的11份Grid273已评分文件中该口径最好；这是预先使用的自定义比较，**不是官网综合榜名次**。

相对V5只有MAPE下降（19.732179%），其余四项上升，尤其≥1万掩码上升1.300599%。相对R70，MAPE下降69.699376%，≥10万掩码下降0.105314%，MAE/RMSE及≥1万掩码上升。不能称全指标提升、帕累托改进或单项冠军。没有新的完整榜单证据，也未由代理选择最终提交。

## 来源和预期核查

本次就是此前生成的V12，SHA256 `e90a1559256c2f50e3aa20d201679b7056cd142414bcdc5bbaa03d4d230ebd46`。本轮此前新增40次GPU树模型训练及3次R8历史窗口LSTM训练；树模型未采用，正式R8/V5权重复用，V12由重新筛选融合系数生成。收到官网成绩之后没有新增训练，不能把这次官网成绩归因于之后的模型。

原有历史窗口MAPE下降5.72%–16.27%、自定义综合下降0.44%–0.88%，属于反复用于调参的历史回看。本次官网MAPE下降19.73%、自定义综合下降1.31%；≥10万掩码此前历史上微降，但官网反而上升0.104565%，以官网为准。MAE/RMSE实测均位于事前条件上界130087.8781/566958.4297内；这些上界不是预计分数。

当前V12可作为该自定义综合口径的新基准，V5、R70、R75及GPU1仍保留其不同指标优势。**V6仍未提交，无V6官网成绩，不能据此证明V12优于V6。**

## 复算和材料

- `V12_OFFICIAL_FEEDBACK_20261109.json`：截图成绩、时间、编号、文件身份和完整对照。
- `GRID273_OFFICIAL_HISTORY_20261109.json`：11份同文件完整五项记录及固定R70口径排序。
- `V12_OFFICIAL_VERIFICATION_20261109.json`：独立算术、事前边界及身份检查。
- `record_v12_official.py`：从固定截图数据重算全部对照，没有使用隐藏真值。
- [此前训练权重、缓存、独立CPU重放及失败实验归档](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-r8-budget-control-20261109)。原研究包保留其生成时“未评分”历史状态，本节记录后续真实成绩。

'''+f'[本次官网记录与CSV]({release})\n'
    (ROOT/'V12_OFFICIAL_RESULT.md').write_text(report,encoding='utf-8',newline='\n')
    note='''## XMTech Grid273 V12官网实测：综合下降1.308%，MAPE改善（2026-11-09）

`grid273_R70_R8_BUDGET_FUSION_V12.csv` 于01:11:16（Asia/Shanghai）评分，编号 `4adccd8c-e188-47eb-ad89-eaad18e421f4`，评分器 `aie1903-pdf-1`。以下五项来自同一份文件。

| 指标 | V5官网 | V12官网 | 误差相对变化 |
|---|---:|---:|---:|
'''+table+'''

固定R70归一化五项均值下降 **1.308131%**，目前记录11份Grid273文件中该口径最低；这是自定义单文件比较，不是官网总排名。**仅MAPE下降，其余四项上升**，不可称全指标提升。V12可作为当前综合比较基准，旧文件仍保留，最终提交未由代理指定。V6仍未提交。

本轮40次GPU树模型训练未采用；3次R8历史补训统一验证预算，正式模型复用已有权重，重新选择融合系数产生V12。官网结果更新的是此前未评分候选，不是新增主干训练的成绩。

'''+f'[官网反馈、CSV和完整对照]({release})\n\n以下为历史记录，后续成绩以本节为准。\n\n'
    (ROOT/'MAIN_NOTE_V12_OFFICIAL.md').write_text(note,encoding='utf-8',newline='\n')
    status=json.loads((ROOT/'FINAL_STATUS_20261109.json').read_text());status.update(status='v12_official_feedback_recorded',candidate_official_result=record['metrics'],candidate_official_submission_id=record['submission_id'],fixed_r70_mean_reduction_vs_v5_pct=compare['V5']['fixed_r70_mean_error_reduction_pct'],v6_official_result=None)
    write('FINAL_STATUS_20261109.json',status)
    with (ROOT/'CURRENT_STATUS.md').open('a',encoding='utf-8',newline='\n') as f:f.write('\nLATEST OFFICIAL FEEDBACK (2026-11-09 01:11:16 Asia/Shanghai): V12 scored128996.4972/563403.6921/175.8204/50.1830/41.2615. Fixed-R70 mean improved1.308131% versusV5; onlyMAPE improves, other4worsen. V6 remains unsubmitted. See V12_OFFICIAL_RESULT.md.\n')
    print(json.dumps(verify))
if __name__=='__main__':main()
