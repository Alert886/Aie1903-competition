"""Write a concise, source-backed Chinese readout from completed fixed results."""
from pathlib import Path
import json

R=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text(encoding='utf-8'))

def main():
    s=read(R/'round_summary.json')
    lines=['# 本轮结果', '',
        '本轮保留标准：至少四项平均指标改善、平均相对误差下降、多数窗口改善，单个窗口单项退步不超过2%。五项改善优先。', '',
        f"默认候选：`{s['recommended_candidate']}`。"+('本轮通过升级门槛。' if s['default_changed'] else '本轮未出现通过完整门槛的新融合候选，保留已有稳定版。'), '',
        '## 融合结果', '',
        '| 方案 | 相对固定目标误差下降 | 相对本轮开始稳定版下降 | 改善指标 | 改善窗口 | 保留 |',
        '|---|---:|---:|---:|---:|---|']
    for branch in s['hybrid_branches'].values():
        for row in branch['confirmation']:
            p=row['published']['all'];t=row['target']['all']
            lines.append(f"| `{row['name']}` | {t['mean_gain_percent']:.6f}% | {p['mean_gain_percent']:.6f}% | {p['metric_wins']}/5 | {p['fold_wins']}/6 | {'是' if row['qualifies_upgrade'] else '否'} |")
    lines+=['', '正数表示误差降低，负数表示变差。开发未通过的分支没有追加后续窗口评分。', '',
        '## 纯 LSTM', '',
        '| 方案 | 相对旧最佳纯组合下降 | 平均指标改善 | 开发窗口改善 |',
        '|---|---:|---:|---:|']
    pure=s['pure_flatness']['best_DEV'];c=pure['comparisons']['bestpure']
    lines.append(f"| 最佳单种子 `{pure['id']}` | {c['mean_gain_percent']:.6f}% | {c['improved_metrics']}/5 | {c['winning_windows']}/3 |")
    for row in s['pure_seed_average']['results']:
        c=row['comparisons']['bestpure']
        lines.append(f"| {'三种子候选' if row['role']=='candidate' else '三种子普通训练控制'} | {c['mean_gain_percent']:.6f}% | {c['improved_metrics']}/5 | {c['winning_windows']}/3 |")
    lines+=['', '纯 LSTM 的训练只使用比赛历史数据，三个种子的预测相加取平均。普通训练控制仅用于解释收益，不作为候选。以上为开发结果，不能当作六窗口结论。', '',
        '## 复现与结论边界', '',
        '数值来自 `round_summary.json`，其源文件哈希、独立评分审计及冻结记录可逐项检查。教学 Notebook 已执行；查看各实验目录的 README 可恢复训练环境和权重。', '',
        '六个历史窗口被反复查看且互有重叠，本轮属于探索性回测。没有独立盲测，也没有执行比赛提交。下一轮若继续拟合，应优先取得新的验证数据，避免只改善熟悉的几个窗口。', '']
    (R/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print('CONCLUSION_WRITTEN',s['status'])

if __name__=='__main__':main()
