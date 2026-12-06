"""Describe both frozen experiments without selecting from historical scores."""
from pathlib import Path
import json,hashlib,html
import pandas as pd
ROOT=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text(encoding='utf-8'))
rows=[]
for version,label in [('v3','上一版 LSTM'),('v4','最新一版 LSTM')]:
    out=ROOT/'runs'/version
    summary=read(out/'summary.json'); conclusion=read(out/'conclusion.json')
    scores=pd.read_csv(out/'historical_comparison.csv').set_index('model')
    rows.append({'version':version,'lstm':label,'lstm_weight':summary['lstm_weight'],
        'development_mean_gain_percent':100*(1-summary['development_relative_mean']),
        'pure_lstm_error_increase_vs_aligned_original_percent':-scores.loc['scratch_lstm','gain_vs_original_percent'],
        'hybrid_mean_gain_vs_latest_percent':scores.loc['latest_plus_lstm','gain_vs_latest_percent'],
        'historical_metric_wins_vs_latest':int((pd.read_csv(out/'latest_comparison.csv').relative_improvement_percent>0).sum()),
        'all_development_folds_pass':conclusion['all_development_folds_pass'],
        'candidate_sha256':read(out/'latest_plus_lstm_candidate_manifest.json')['sha256']})
table=pd.DataFrame(rows);table.to_csv(ROOT/'comparison.csv',index=False)
display=table[['lstm','development_mean_gain_percent','hybrid_mean_gain_vs_latest_percent','historical_metric_wins_vs_latest','all_development_folds_pass']].rename(columns={
    'lstm':'LSTM 分支','development_mean_gain_percent':'开发平均改善(%)','hybrid_mean_gain_vs_latest_percent':'重复历史平均改善(%)',
    'historical_metric_wins_vs_latest':'历史改善指标数','all_development_folds_pass':'全部开发折通过'})
body='<h1>原方案 + 从零 LSTM：有小幅互补，尚不稳定</h1>'
body+='<p>两版 LSTM 均只用开发折选出 <strong>95% 原方案 + 5% LSTM 的算术平均</strong>。随后把相同权重直接用于引用任务中已冻结的 LoRA + 平滑时刻修正方案；没有根据重复历史分数重新调权重。</p>'
body+=display.to_html(index=False,float_format=lambda x:f'{x:.5f}')
body+='<p>两版都在起点 864 的开发折退步。三个开发评分区间重叠，历史检验也早已曝光。新版独立 LSTM 在开发集选择胜出，但历史表现更差；两版融合的开发均值均略有改善，却缺乏跨折一致性。表格完整保留这些结果，没有按历史分数选取分支。以上改善为五项误差比值的均值，<strong>不是官方综合分或隐藏测试增益</strong>。旧提交 CSV 的校准方式不同，不能将本表当成旧提交和新提交的正式成绩差异。</p>'
for version,label in [('v3','上一版'),('v4','最新一版')]:
    body+='<h2>'+label+'融合的指标变化</h2>'
    body+=pd.read_csv(ROOT/'runs'/version/'latest_comparison.csv').rename(columns={'metric':'指标','latest_foundation':'引用任务的新方案','plus_lstm':'再加入 LSTM','relative_improvement_percent':'相对改善(%)，正数更好'}).to_html(index=False,float_format=lambda x:f'{x:.5f}')
    body+=f'<p><a href="runs/{version}/report.html">详细实验记录</a> · <a href="runs/{version}/latest_plus_lstm_candidate.csv">实验候选 CSV</a></p>'
body+='<h2>为什么更弱的模型仍可能有帮助</h2><p>两者有时向不同方向出错。真实值为 100，原方案预测 120，LSTM 预测 70；80%/20% 混合得到 110，比两者各自更接近真实值。本实验只给 LSTM 5% 权重，因为权重太大可能把其整体偏差带入结果。</p>'
body+='<h2>额外验证和成本</h2><p>另对三种训练目标分支与上一版 LSTM 做 56 种混合，没有组合在全部开发折都通过均衡标准，按登记规则停止，没有继续在历史检验里挑分数。LSTM 完全从随机权重训练，外部模型预测只在最后融合，未用于训练或蒸馏。</p>'
body+='<p>同一 5090 上最新六成员 LSTM 的完整 217×289 预测预热中位数约 0.085 秒；原融合参考约 2.34 秒。混合部署仍需要运行两部分，不能用读取缓存的耗时冒充推理耗时。两部分串行耗时相加约 2.43 秒，仅作估计，不是整套联合测速。</p>'
body+='<p>已保存所有配置、种子、失败结果、哈希、权重和已执行 Notebook。旧候选保留，比赛未提交。当前建议继续把原方案作为稳定参考，混合文件保留为实验候选；不能承诺提高隐藏测试排名。</p>'
(ROOT/'summary.html').write_text('<!doctype html><meta charset="utf-8"><title>LSTM 融合实验</title><style>body{font:16px system-ui;line-height:1.7;max-width:1100px;margin:32px auto;padding:0 20px;color:#172033}table{border-collapse:collapse;font-size:14px}td,th{padding:9px;border:1px solid #ddd}h2{margin-top:28px}a{color:#1265b0}</style>'+body,encoding='utf-8')
print(table.to_string(index=False))
