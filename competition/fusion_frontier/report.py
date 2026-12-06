"""Render source-backed results and execute the teaching notebook."""
import html,json
from common import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat
from nbclient import NotebookClient

def main():
    out=ROOT/'reports';out.mkdir(exist_ok=True)
    summary=read_json(ROOT/'runs/verified_summary.json');frozen=read_json(ROOT/'runs/frozen.json');conf=read_json(ROOT/'runs/confirmation.json')
    rows=[]
    for r in summary['rows']:
        rows.append({'origin':r['origin'],'timestamp':r['timestamp'],'role':r['role'],'mean_gain_pct':r['gain_percent'],
            'metric_wins':r['wins'],**r['metric_gain_percent']})
    frame=pd.DataFrame(rows);frame.to_csv(out/'fold_metrics.csv',index=False)
    intervals=pd.DataFrame(summary['paired_block_bootstrap']).set_index('origin')
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
    gains=frame.mean_gain_pct.to_numpy();lows=intervals.loc[frame.origin,'low'].to_numpy();highs=intervals.loc[frame.origin,'high'].to_numpy()
    colors=['#0f766e' if x=='confirmation' else '#64748b' for x in frame.role]
    ax.bar(np.arange(6),gains,color=colors,width=.6)
    ax.errorbar(np.arange(6),gains,yerr=np.stack([gains-lows,highs-gains]),fmt='none',color='#172033',capsize=4)
    ax.axhline(1,color='#d97706',linestyle='--',label='1% target for each group average')
    from matplotlib.patches import Patch
    ax.set_xticks(np.arange(6),[str(o) for o in frame.origin]);ax.set_xlabel('Forecast origin (row index)');ax.set_ylabel('Mean relative error reduction (%)')
    ax.set_title('Frozen load-gated tree + LSTM fusion')
    handles,labels=ax.get_legend_handles_labels();ax.legend(handles+[Patch(color='#64748b'),Patch(color='#0f766e')],labels+['Development','Frozen confirmation'],frameon=False,fontsize=9)
    fig.savefig(out/'improvement.png',dpi=160);plt.close(fig)
    family=read_json(ROOT/'runs/family_summary.json')
    family_frame=pd.DataFrame([{'family':r['family'],'best_development_gain_pct':100*(1-r['mean_ratio']),
        'all_development_gates_pass':r['strict_pass'],'selected_variant':r['name']} for r in family])
    family_frame.to_csv(out/'families.csv',index=False)
    source_links=''.join(f'<li><a href="{html.escape(r["url"])}">{html.escape(r["method"])}</a> — {html.escape(r["use"])}</li>' for r in read_json(ROOT/'research_sources.json'))
    table=frame.round(4).to_html(index=False,border=0)
    coef=np.asarray(frozen['selection']['coefficients']);weights=pd.DataFrame({'predicted_load':['<300k','300k–1m','>=1m'],'foundation':1-coef[:3]-coef[3:],'tree':coef[:3],'LSTM':coef[3:]})
    seed=pd.DataFrame(summary['single_seed_results']);seed['gain_pct']=100*(1-seed.relative_mean)
    bench=read_json(ROOT/'runs/reload_cuda.json')
    seeds=seed.groupby('seed').agg(mean_gain_pct=('gain_pct','mean'),minimum_fold_gain_pct=('gain_pct','min'),all_fold_gates=('passes','all'))
    body=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>融合方案提升 1%：实验结果</title>
    <style>body{{font:16px/1.65 system-ui;background:#f4f6f8;color:#182433;margin:0}}main{{max-width:1100px;margin:35px auto;padding:30px;background:white;border-radius:16px}}h1{{font-size:30px}}h2{{font-size:21px;margin-top:35px}}.hero{{background:#e5f3f0;padding:22px;border-radius:12px}}.num{{font-size:38px;color:#0f766e;font-weight:700}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:8px;border-bottom:1px solid #dce3e8;text-align:right}}th{{background:#eef3f7}}img{{max-width:100%}}code{{background:#eef3f7;padding:2px 4px}}a{{color:#0f766e}}</style><main>
    <h1>原融合方案，再降低 1% 相对误差</h1><div class="hero"><span class="num">{summary['mean_gain_percent']:.2f}%</span> 六个历史区间的平均降幅<p>开发三折 {100*(1-frozen['mean_ratio']):.4f}%；冻结后三折 {100*(1-conf['mean_ratio']):.4f}%。六折均通过预设均衡门槛，确认三折各项指标全部改善。</p></div>
    <p>基准：同起点重建的 Chronos-2＋TimesFM＋LoRA＋时刻平滑。内部指标为五项误差比值的等权均值，并非官方综合分。历史日期已被反复查看，窗口也重叠；隐藏测试集结果未知。不能把这些数字解释为旧提交 CSV 的官方成绩差。</p>
    <h2>逐区间与逐指标</h2><p>正数表示误差下降，负数表示退步。MAPE、M3、M6 的改善也都是相对百分比。M3/M6 分别只统计真实值至少 30 万/100 万的样本。</p>{table}<img src="improvement.png" alt="六个区间的误差降幅及区间">
    <p>误差线：2 小时循环分块、配对重采样 2,000 次的描述性 95% 区间。没有校正重复选择或区间重叠，不能据此宣称独立统计显著。各区间并非都超过 1%，最早一折为 0.86%。</p>
    <h2>为什么这次有效</h2><p>现有 LSTM 的日内走势与原模型有互补性，但全局加大权重会损害部分指标。浅层树先修正可重复的历史偏差，再按<strong>预测流量</strong>分档分配两条辅助分支的权重，低流量档允许较大修正，高流量档更保守。每个辅助预测相对原方案的比值先截断到 1/1.5—1.5，防止极端修正。</p>{weights.round(6).to_html(index=False,border=0)}
    <p>主要收益来自 MAPE。开发区间的 RMSE 最多退步约 0.45%，不能称所有指标处处获胜。六个权重在开发集上优化，所以仍有调参偏差；冻结后未根据另外三折重选权重。</p>
    <h2>方法试验与失败结果</h2>{family_frame.round(4).to_html(index=False,border=0)}
    <p>共 95 种预测方案、760 次单分支融合评分、1,000 次双分支融合评分及 4 个分档配方。表内未通过的方向保留在记录中。网络结构为论文机制改编，并非完整论文复现。IBM TTM 实际下载并测试了 512→336 步权重，截取前 289 步；原始流量和对数输入两种方式均未通过三折门槛。TabPFN-TS 与 Moirai 仅作调研，没有测试。</p>
    <h2>随机种子与可复现性</h2>{seeds.round(4).to_html(border=0)}<p>单种子均有正的平均收益，但两个种子未满足所有开发折的“三项改善”门槛。最终交付采用三种子的等权 LSTM 预测。小批量学习、预测起点之后的数据扰动、第 289 步季节滞后、权重重载、五指标复算、CSV 格式及旧文件哈希检查均已通过。</p>
    <h2>计算与交付</h2><p>本轮额外 GPU 阶段计费约 {summary['new_gpu_stage_hours']:.3f} 小时，累计约 {summary['total_gpu_stage_hours']:.3f}/48 小时；包含加载、检查和少量 CPU 调度等待，不等同于 GPU 满负荷时长。树模型在本机 CPU 训练。预训练历史成本未知。</p>
    <p>同一台 5090 上，新增树＋三个 LSTM＋融合的 217×289 任务，20 次预热后测量中位数 {bench['median_seconds']*1000:.1f} ms，P95 {bench['p95_seconds']*1000:.1f} ms，峰值分配显存 {bench['peak_cuda_bytes']/2**20:.1f} MiB。此处不含必须另行执行的原基础模型推理。GPU 重载预测最大差值 {bench['max_abs_reload_difference']:.3g}。</p>
    <p>候选：<code>runs/cell_217_frontier_candidate.csv</code>，289 行、217 小区，未自动提交。SHA-256：<code>{summary['candidate']['sha256']}</code>。</p>
    <h2>原始来源</h2><ul>{source_links}</ul></main></html>'''
    (out/'report.html').write_text(body,encoding='utf-8')
    path=ROOT/'output/jupyter-notebook/frontier-results.ipynb';nb=nbformat.read(path,as_version=4)
    m=nbformat.v4.new_markdown_cell;c=nbformat.v4.new_code_cell
    nb.cells=[m('# 融合方案再降低 1% 相对误差\n\n目的：用统一的五指标和时间起点评价多个算法，冻结后检验能否在多个历史区间改善。这里是复用历史回测，不是隐藏测试。'),
      c("from pathlib import Path\nimport json, numpy as np, pandas as pd\nfrom IPython.display import display, Image\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'protocol.json').exists())\nnp.random.seed(42)\nread=lambda p: json.loads((ROOT/p).read_text(encoding='utf-8'))\ns=read('runs/verified_summary.json')\nf=read('runs/frozen.json')\nprotocol=read('protocol.json')\nprint(protocol['success'])"),
      m('## 评价口径\n\n每个起点先计算 MAE、RMSE、MAPE、M3、M6，再计算新方法/基准的五个误差比值的均值。`100×(1−均值)` 是这里的改善百分比。M3/M6 依据真实值确定评分群体，但融合分档只依据预测值，避免偷看未来。'),
      c("folds=pd.read_csv(ROOT/'reports/fold_metrics.csv')\ndisplay(folds.round(4))\nprint('六折平均改善：',round(s['mean_gain_percent'],4),'%')\nassert s['all_six_pass']"),
      c("display(Image(filename=str(ROOT/'reports/improvement.png')))"),
      m('## 树与 LSTM 的互补\n\n树模型用已兑现的历史预测残差训练，小区身份、时间、季节走势和两个基础模型的分歧作为特征。LSTM 仍从随机权重训练，不读取基础模型预测作为训练标签。\n\n设原预测为 F，辅助预测为 A。先令 B(F,A)=exp(log(1+F)+clip(log(1+A)−log(1+F),±log(1.5)))−1。最终 P=F+w_tree(B(F,T)−F)+w_lstm(B(F,L)−F)。权重仅依赖 F 所在的流量档位。'),
      c("coeff=np.array(f['selection']['coefficients'])\nweights=pd.DataFrame({'预测流量':['<30万','30万—100万','≥100万'],'原方案':1-coeff[:3]-coeff[3:],'树模型':coeff[:3],'LSTM':coeff[3:]})\ndisplay(weights.round(6))\nassert np.allclose(weights.iloc[:,1:].sum(axis=1),1)"),
      m('## 各方向实际结果\n\n更大的网络没有自动获胜。此次最有效的新增信息来自历史误差校准及流量分档。失败方法与全部开发评分保留，不能只展示最终赢家。'),
      c("display(pd.read_csv(ROOT/'reports/families.csv').round(4))\nprint('单分支评分次数',len(read('runs/screening.json')),'双分支评分次数',len(read('runs/combination_screen.json')))"),
      m('## 稳定性与边界\n\n误差主要在 MAPE 上下降；开发折有少量 RMSE/M6 退步。单个随机种子有正平均收益，但不都通过每折门槛，因此交付使用三个种子的平均。分块区间没有校正调参偏差，不能作独立泛化证明。'),
      c("seed=pd.DataFrame(s['single_seed_results']);seed['gain_pct']=100*(1-seed.relative_mean)\ndisplay(seed.groupby('seed').agg(平均改善=('gain_pct','mean'),最小区间改善=('gain_pct','min'),所有门槛通过=('passes','all')).round(4))\ndisplay(pd.DataFrame(s['paired_block_bootstrap']).round(4))"),
      m('## 文件与复现检查\n\n`python predict_candidate.py --device cpu --out new_prediction.csv` 会从保存权重重新推理，并校验与 GPU 参考结果一致。原方案推理缓存另有数据与文件哈希。没有自动执行比赛提交。'),
      c("import hashlib\np=ROOT/'runs/cell_217_frontier_candidate.csv'\nassert hashlib.sha256(p.read_bytes()).hexdigest()==s['candidate']['sha256']\nframe=pd.read_csv(p)\nassert frame.shape==(289,218)\nassert np.isfinite(frame.iloc[:,1:]).all().all() and (frame.iloc[:,1:]>=0).all().all()\nassert s['causal_feature_mutation_pass'] and s['step289_seasonal_pass'] and s['old_candidate_unchanged']\nprint('验证通过；候选未提交。')\nprint('本轮 GPU 阶段小时：',round(s['new_gpu_stage_hours'],4))\ndisplay(pd.Series(s['versions'],name='版本'))"),
      m('## 来源\n\n'+ '\n'.join(f'- [{r["method"]}]({r["url"]})：{r["use"]}' for r in read_json(ROOT/'research_sources.json')))]
    nbformat.write(nb,path)
    NotebookClient(nb,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute();nbformat.write(nb,path)
    assert all(cell.execution_count is not None for cell in nb.cells if cell.cell_type=='code')
    print('REPORT_AND_NOTEBOOK_READY',len(nb.cells),flush=True)
if __name__=='__main__':main()
