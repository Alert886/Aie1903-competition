"""Add result tables to the teaching notebook, without changing experiment code."""
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[2]
path=ROOT/'output/jupyter-notebook/lstm-experiment.ipynb'
nb=nbf.read(path,as_version=4)
nb.cells=[c for c in nb.cells if not c.metadata.get('post_experiment_analysis')]
md=nbf.v4.new_markdown_cell
code=nbf.v4.new_code_cell
cells=[
    md('## 9. 完整开发折对照与消融\n以下表格按三个开发折分别评分后取均值，区间有重叠，不能用于声称统计显著性。`relative_mean` 为五指标相对融合基准的误差比值均值，小于 1 才表示内部选型指标改善。'),
    code("display(pd.read_csv(RUN/'reports/development_means.csv'))\nablation=pd.read_csv(RUN/'reports/ablation_comparison.csv')\ndisplay(ablation)\nablation.plot.bar(x='removed',y='relative_mean',rot=20,figsize=(9,3),legend=False,ylabel='Mean relative error'); plt.axhline(1,color='gray',ls='--'); plt.tight_layout(); plt.show()"),
    md('## 10. 冻结方案和多种子稳定性\n每个种子先只用开发折决定轮数，正式重训使用其三个最佳轮数的中位数。单模型和种子平均也只在开发折中选择。'),
    code("frozen=json.loads((RUN/'frozen.json').read_text())\ndisplay(pd.DataFrame([{'seed':m['config']['seed'],'epochs':m['epochs'],**m['config']} for m in frozen['members']]))\nprint('Selected mode:',frozen['selected']['mode'])\ncandidates=json.loads((RUN/'candidates.json').read_text())\nseed_rows=[]\nfor i,c in enumerate(candidates):\n    for r in c['replicas']:\n        seed_rows.append({'candidate':i+1,'mode':c['mode'],'seed':r['config']['seed'],'relative_mean':r['rank_key'][0]})\ndisplay(pd.DataFrame(seed_rows))"),
    md('## 11. 历史检验的误差来源\n先比较完整五指标，再比较预测前、中、后段与大流量点。逐小区表格保留在 `reports/audit_cell_comparison.csv`；这些结果只用于解释，不用于重新换模型。'),
    code("display(pd.read_csv(RUN/'reports/all_audit_metrics.csv'))\nsegments=pd.read_csv(RUN/'reports/audit_segment_comparison.csv')\ndisplay(segments)\nsegments.pivot(index='segment',columns='model',values='MAPE').plot.bar(rot=20,figsize=(10,3),ylabel='MAPE (%)'); plt.tight_layout(); plt.show()"),
    md('## 12. 成本与使用限制\n区分一次正式重训耗时、整轮选型实验耗时，以及上线后每次预测的耗时。预训练模型的历史预训练费用未知。所有推理均完成 217×289 个预测，GPU 同步后计时。'),
    code("cost=json.loads((RUN/'reports/cost_summary.json').read_text())\nprint('Final scratch fit seconds:',cost['selected_final_fit_seconds'])\nprint('Experiment occupied GPU hours:',cost['all_experiment_occupied_gpu_hours'])\nentries={'Scratch LSTM':cost['lstm'],'Fusion':cost['foundation_models']['fusion']}\nsolo=RUN/'reports/solo_benchmark.json'\nif solo.exists(): entries.update(json.loads(solo.read_text()))\nfields=['cold_model_load_features_first_forecast_seconds','median_seconds','p95_seconds','parameters','weight_bytes','peak_allocated_bytes']\ndisplay(pd.DataFrame([{ 'model':k,**{field:v.get(field) for field in fields}} for k,v in entries.items()]))\ncandidate=pd.read_csv(RUN/'candidate.csv')\nassert candidate.shape==(289,218) and candidate.columns.tolist()==['timestamp',*DATA.columns]\nassert np.isfinite(candidate[DATA.columns].to_numpy()).all() and (candidate[DATA.columns]>=0).all().all()\nprint('Candidate validated; not submitted.')"),
]
for cell in cells: cell.metadata['post_experiment_analysis']=True
nb.cells.extend(cells)
nbf.validate(nb); nbf.write(nb,path)
print(path)
