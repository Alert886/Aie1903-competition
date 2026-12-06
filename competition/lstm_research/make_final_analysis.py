"""Interpret saved frozen forecasts; no fitting, selection, or submission occurs here."""
import json
import html
from pathlib import Path
import numpy as np
import pandas as pd
from research.common import ROOT,BASE,Data,AUDIT,FINAL,METRICS,metrics,read_json,write_json,sha

def main():
    out=ROOT/'runs/main'; report=out/'reports'; data=Data()
    audit=read_json(out/'audit.json'); frozen=read_json(out/'frozen.json')
    per_member=[]
    for i,member in enumerate(frozen['members']):
        p=np.load(out/f'final_models/{AUDIT}/{i}/prediction.npy')
        s=metrics(data.values[AUDIT:AUDIT+289],p)
        per_member.append({'method':f'Frozen member seed {member["config"]["seed"]}',**{k:s[k] for k in METRICS}})
    per_member.append({'method':'Frozen seed mean',**{k:audit['scores'][k] for k in METRICS}})
    per_member.append({'method':'Foundation fusion',**{k:audit['reference'][k] for k in METRICS}})
    pd.DataFrame(per_member).to_csv(report/'fixed_single_vs_ensemble.csv',index=False)
    first=np.load(out/f'final_models/{FINAL}/0/prediction.npy')
    candidate=pd.DataFrame(first,columns=data.columns); candidate.insert(0,'timestamp',data.timestamps[FINAL:])
    candidate.to_csv(out/'candidate_seed42.csv',index=False)
    write_json(out/'single_candidate_manifest.json',{'sha256':sha(out/'candidate_seed42.csv'),'seed':42,
                'primary_candidate':False,'submitted':False,'source':'already frozen first ensemble member; no audit-driven selection'})
    segment=pd.read_csv(report/'horizon_and_peaks.csv')
    a=segment[segment.model=='Frozen scratch recurrent model'].set_index('segment')
    b=segment[segment.model=='Fusion with clock correction'].set_index('segment')
    changes=100*(a[METRICS]/b[METRICS]-1)
    changes.to_csv(report/'segment_error_change_percent.csv')
    old=read_json(BASE/'runs/main/candidates.json')[0]['rank_key'][0]
    new=frozen['selected']['rank_key'][0]
    notes={
        'development_improvement_vs_old_scratch_percent':100*(1-new/old),
        'audit_error_increase_percent':{k:100*(audit['scores'][k]/audit['reference'][k]-1) for k in METRICS},
        'diagnosis':[
            '原版与扩展版只在开发折进行选型比较；不能据此声称扩展版在最终历史段胜过未做该段检验的原版 LSTM。',
            '最终整体五项均落后于外部融合，但误差差距不是随预测步数单调增大：前段更差，末段部分指标反而更好。单纯归因于预测跨度过长不符合这次诊断。',
            '更大模型可以降低训练损失，但没有普遍改善开发误差；选定配置三个种子的开发最佳轮数中位数均为 3。现有证据更支持小样本下的泛化/时段模式刻画不足，而非显存不足。',
            '只有六天历史，未进行独立数据规模干预或新的盲测，无法严格分离数据量不足与模型设计各自造成的差距。',
            '窗口归一化、历史跨小区信息及注意力在确认消融中表现为有益；趋势分解收益很小，多尺度移除后单种子略有改善，不能声称每个模块都有效。',
            '季节残差开关也改变预测头初始化；其比较反映完整训练配置，不能把差异完全归因于残差公式。',
            '精度优先时，本次证据支持保留原融合方案。低延迟/部署成本优先时，可把从零训练 LSTM 作为有明确精度代价的备选。',
        ],
        'measurement_notes':[
            '内部五指标相对误差均值不是官方综合分。',
            '所谓冷启动具体指权重加载到第一次完整预测，不含 Python 解释器及 CUDA 上下文初始化。',
            '3.17 倍数据后端加速来自相同小 LSTM 的数据供给与前反向微基准，不代表整轮实验同幅提速。',
            '单模型和各成员成绩仅用于报告预先冻结的成员，未用于事后替换主候选。',
        ],
    }
    write_json(report/'interpretation.json',notes)
    path=report/'report.html'; text=path.read_text(encoding='utf-8')
    marker='<h2>实验解释与失败结论</h2>'
    if marker not in text:
        addition=marker+'<ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in notes['diagnosis'])+'</ul>'
        addition+='<h2>冻结成员与平均模型</h2>'+pd.DataFrame(per_member).to_html(index=False,float_format=lambda x:f'{x:.4f}')
        addition+='<h2>测量口径</h2><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in notes['measurement_notes'])+'</ul>'
        text=text.replace('<h2>解读边界</h2>',addition+'<h2>解读边界</h2>')
        path.write_text(text,encoding='utf-8')
    print('READ-ONLY FINAL INTERPRETATION COMPLETE')

if __name__=='__main__': main()
