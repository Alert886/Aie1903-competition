"""Report weekend-priority retraining without calling weekday tests weekend evidence."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT,METRICS,read,write,sha
from round40_weekend_eval import OUT


def markdown_table(frame,names):
    rows=['| 模型 | MAE | RMSE | MAPE | Masked ≥30万 | Masked ≥100万 |','|---|---:|---:|---:|---:|---:|']
    for name,label in names:
        row=frame.loc[frame.model==name].iloc[0]
        rows.append('| '+label+' | '+' | '.join(f'{row[k]:.4f}' for k in METRICS)+' |')
    return rows


def main():
    folder=OUT/'evaluation2000';scores=pd.read_csv(folder/'weekday_stress_scores.csv')
    short=pd.read_csv(OUT/'weekday_stress_scores.csv');sunday=pd.read_csv(folder/'sunday_halfday_scores.csv')
    check=read(OUT/'runs2000/verification.json')
    metadata=read(OUT/'runs2000/weekend_priority/s42/1728/complete.json')
    durations=[read(p)['seconds'] for root in ['runs','runs2000'] for p in (OUT/root).glob('*/s*/*/complete.json')]
    lines=['# Cell30 R40：按用户要求重新训练周末优先模型','',
           '## 日期核对','',
           '截图跨7个日历日期，但共有1728个5分钟采样点，相当于6天采样量。首尾时间间隔为5天23小时55分。','',
           '| 日期 | 星期 | 记录数 |','|---|---|---:|',
           '| 11月30日 | 周六 | 2（23:50、23:55） |','| 12月1日 | 周日 | 288 |',
           '| 12月2日至5日 | 周一至周四 | 每天288，共1152 |','| 12月6日 | 周五 | 286（至23:45） |','',
           '可以抽出周日真实值，但若要模拟时间预测，必须有预测起点之前的训练历史。把之后周一至周五用于训练、再回头预测周日不是干净的时序回测。12月7日周六真实值没有提供。','',
           '## 已执行的方案','',
           '- 从随机权重重训共享LSTM，48步历史输入、32个隐藏单元、4维小区嵌入；未来时间、是否周末和预测步位置进入预测头。没有使用预训练权重、教师预测或外部训练数据。',
           '- 三组仅调整时间样本权重：周末均为1，工作日分别为1、0.05、0。归一化也按同一训练权重计算。',
           '- 每组使用种子42、1903，相同结构与固定步数。先完成26次400步训练；看到压力测试较差后，另外登记26次2000步重训，检验是否训练不足。两阶段模型和结果均保留。',
           '- 主研究候选预先固定为工作日权重0.05的两种子平均，不按工作日评分临时挑权重。',
           '- 为利用周日，采用“历史48步→一个可观测未来步”的多步训练样本，预测步跨度为0至288；所有训练标签严格早于评测起点，不把缺失的289步周日完整窗口补造出来。',
           '- 增加6阶日内Fourier岭回归，分别用相同三组权重，检验简单周日周期曲线；另输出R36加受限LSTM修正的保守对照。', '',
           f"正式起点的周末优先LSTM有{metadata['eligible_target_rows']}种可采样目标时刻；约每四个标签中三个来自周日。所有模型实际参数量为{metadata['parameters']}。",'',
           '**周末全权重组的限制**：排除工作日后，仅剩242个可用于48步输入之后训练的周日目标时刻，最大已训练lead为241（第242步）。第243至289步没有同类训练样本，首日凌晨也缺少足够前置输入；所以完全删除工作日不是等价的数据替换。','',
           '## 2000步模型：工作日压力测试，非周末验证','',
           '以下是同一三个非重叠历史区间的五项具体分数。它们主要是工作日，不能据此证明周六模型效果；同样，也不能因为目标是周六就忽略明显的泛化退化。','']
    lines+=markdown_table(scores,[('R36','R36固定基准'),('lstm_equal','LSTM：日期等权'),
        ('lstm_weekend_priority','LSTM：周末优先'),('lstm_weekend_only','LSTM：仅周末标签（原日历输入，仅诊断）'),
        ('lstm_weekend_only_constant_flag','LSTM：仅周末标签（日历特征固定）'),
        ('fourier_equal','周期模型：日期等权'),('fourier_weekend_priority','周期模型：周末优先'),
        ('fourier_weekend_only','周期模型：仅周末'),('R36_weekend_lstm_bounded','R36＋受限周末LSTM修正')])
    lines+=['','仅周末模型的日历标志训练时恒为1，工作日标志0是未见输入。额外复核8个2000步模型，在不改权重的情况下固定这个不可辨识特征为1，并保留原预测。修正后仍存在明显压力测试退化；单个周日还缺少跨午夜、完整289步的训练样本，不能把这一现象简单等同于“周末规律无效”。导出的仅周末CSV使用修正版。','',
            '## 排除训练不足：400步与2000步','',
            '| 配置 | 训练步数 | MAE | RMSE | MAPE |','|---|---:|---:|---:|---:|']
    for name in ['lstm_equal','lstm_weekend_priority','lstm_weekend_only']:
        for steps,frame in [(400,short),(2000,scores)]:
            rr=frame.loc[frame.model==name].iloc[0]
            lines.append(f'| {name} | {steps} | {rr.MAE:.4f} | {rr.RMSE:.4f} | {rr.MAPE:.4f} |')
    lines+=['','## 合法的周日半天测试','',
            '训练截止2024-12-01 11:55，只使用此前146行；评分周日12:00至23:55共144步。无周一至周五训练数据，无周日下午训练标签。','']
    lines+=markdown_table(sunday,[('lstm_two_seed','LSTM两种子平均（2000步）'),('fourier','周期模型'),('last_value','最后观测值保持不变'),('prefix_mean','训练前缀平均值')])
    lines+=['','这个测试不能与官网直接比高低：它只预测半天，训练历史短得多，也不能辨别工作日权重的优劣，因为所有可训练标签都是周末。R36没有相同条件下的周日预测，不将已用过周日训练数据的R36拿来充当合法对照。','',
            '## 验证与可复现材料','',
            f"2000步的26个权重均在GPU重新加载，预测逐点一致；其中{check['models_with_lower_training_loss']}个在固定训练样本上的损失低于随机初始化。该项只证明模型确实学习，不证明预测泛化。",
            '对周日探针和1008起点修改预测起点之后的所有真实值，预测保持一致。周期模型也通过同样隔离检查；最终4个CSV检查了289行、30列目标、时间顺序、有限非负值与缓存一致性。',
            f"两阶段共52次训练，保存的训练循环总耗时约{sum(durations):.1f}秒；在RTX5090现有PyTorch 2.11环境执行，未使用第二台GPU。",
            '- plan.json：预先登记配置及追加2000步训练的原因。',
            '- runs/、runs2000/：52次训练的权重、预测、学习曲线、采样比例与训练标签范围；runs2000/verification.json记录权重复核。',
            '- remote_dependencies.txt：实际服务器依赖版本；source_400_steps.py保存第一阶段源码。',
            '- evaluation2000/weekday_stress_scores.csv、weekday_per_fold.csv、sunday_halfday_scores.csv：最终五指标与逐区间结果。','',
            '## 导出的研究CSV','',
            '- [周末优先重训LSTM](evaluation2000/cell30_R40_WEEKEND_PRIORITY_LSTM.csv)',
            '- [仅周末标签LSTM](evaluation2000/cell30_R40_WEEKEND_ONLY_LSTM.csv)',
            '- [周末优先周期模型](evaluation2000/cell30_R40_WEEKEND_PRIORITY_FOURIER.csv)',
            '- [R36＋受限周末LSTM修正](evaluation2000/cell30_R40_R36_WEEKEND_BOUNDED.csv)','',
            '这些文件用于研究，不称为已经胜过R36，不自动提交或替换官网已评分版本。只有一个完整周日，无法验证“周日规律迁移到周六”是否成立；本次结果不支持仅凭日期跨了7天就认定有完整周六和周日可独立切分。','',
            '复现：GPU运行 `AIE40_STEPS=2000 python round40_weekend_lstm.py --data cell_30_train.csv --out runs2000`；本地运行 `py -3.13 round40_weekend_eval.py --runs runs2000`、`py -3.13 -m unittest test_round40_weekend`、`py -3.13 round40_report.py`。','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    write(OUT/'delivery.json',dict(training_runs=52,final_steps=2000,primary_model='lstm_weekend_priority',
        tests_passed=3,gpu_checkpoints_replayed=26,source_sha256=sha(ROOT/'round40_weekend_lstm.py'),
        weekend_generalization_proven=False,automatic_submission=False,
        artifacts=read(folder/'results.json')['files']))
    print('REPORT',OUT/'README.md')


if __name__=='__main__':main()
