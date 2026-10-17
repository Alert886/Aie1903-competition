"""CPU-only teaching notebook. Reads fixed results; does not train/select models."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output/jupyter-notebook/distribution-review.ipynb'

def main():
    book=nbf.read(OUT,as_version=4);md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    book.cells=[
        md('# 新专家、预测分布解码与纯LSTM增强\n\n'
           '目标仍是相对固定目标再下降1%，不是每轮重置参照。至少四项平均指标改善、整体下降、多数区间改善；'
           '第五项允许有限退步，五项改善优先。所有区间已经曝光且重叠，只是历史探索。以下代码只读已有记录，不启动GPU、不提交比赛。'),
        code("from pathlib import Path\nimport json\nimport numpy as np\nimport pandas as pd\n"
             "parents=[Path.cwd(),*Path.cwd().parents]\n"
             "P=next((p for p in parents if (p/'foundation_gate_20261018').is_dir()),None)\n"
             "if P is None: P=next(p/'competition' for p in parents if (p/'competition/foundation_gate_20261018').is_dir())\n"
             "def read(name): return json.loads((P/name).read_text(encoding='utf-8'))\n"
             "M=['MAE','RMSE','MAPE','M3','M6']\n"
             "summary=read('distribution_20261018/round_summary.json')\n"
             "print('固定目标:',summary['fixed_target'])\nprint('发布参考:',summary['published_reference'])\n"
             "print('本轮是否达到1%:',summary['one_percent_met'])"),
        md('## Time-MoE：公开型号不等于总参数量\n\n'
           '官方50M/200M名称对应不同规模稀疏模型，本次实际总参数约1.13亿/4.53亿。'
           '输入仅使用历史窗口均值及样本标准差做标准化；原值/log1p与288/576长度固定交叉。'
           '`generate`返回上下文加未来，明确取最后289步。对比表正数代表误差下降。'),
        code("assert read('distribution_20261018/timemoe_independent_audit.json')['passed']\n"
             "t=read('foundation_timemoe_20261018/delivery_summary.json')\n"
             "display(pd.DataFrame([{'专家':r['name'],'开发平均下降%':r['published']['mean_gain_percent'],**r['published']['metric_gain_percent']} for r in t['native_DEV']]).round(4))\n"
             "print('合格冻结:',t['selected'],'；新增非零专家:',t['nonzero_expert_count'])"),
        md('## 同一分布可以对应不同的最佳点预测\n\n'
           '均方误差偏好均值，绝对误差偏好中位数。百分比误差会更重视低流量：'
           '在有限正样本上，MAPE决策是按`1/y`加权的中位数。以下是直觉例子，不能当作比赛收益。'),
        code("sample=np.array([1.,10.,100.])\noptions={'均值':sample.mean(),'中位数':np.median(sample),'MAPE加权中位数':1.}\n"
             "display(pd.DataFrame([{'决策':k,'预测值':v,'MAE':abs(sample-v).mean(),'RMSE':np.sqrt(((sample-v)**2).mean()),'MAPE%':100*(abs(sample-v)/sample).mean()} for k,v in options.items()]).round(3))"),
        md('本项目固定每个Sundial样本下限为1，避免百分比风险分母为零；三个种子共384条样本全部使用。'
           '五风险代理由训练前缀的季节朴素误差归一化，阈值事件只根据预测样本。'
           '其中`sqrt(E squared error)`不等于`E RMSE`，它是内部决策代理，不能称官方综合分。'),
        code("risk=read('sundial_decision_20261018/runs/development.json')\n"
             "assert read('sundial_decision_20261018/runs/independent_audit.json')['passed']\n"
             "rows=[{'方案':r['name'],'开发下降%':r['published']['mean_gain_percent'],'改善指标':r['published']['metric_wins'],**r['published']['metric_gain_percent']} for r in risk['candidates']]\n"
             "display(pd.DataFrame(rows).sort_values('开发下降%',ascending=False).head(5).round(6))\n"
             "print('开发冻结:',read('sundial_decision_20261018/runs/frozen.json')['selected'])"),
        md('## 不退步约束与四项改善的区别\n\n'
           '保护项约束`ratio ≤ 1`可能让优化结果恰好停在零提升。'
           '后续另立协议固定要求保护项`ratio ≤ 0.9999`，即至少改善0.01%。'
           '这会改变最优系数，不能把它解释成放宽旧判分。两个开发合格方案随后都没有通过六折保留条件。'),
        code("strict=read('strict_four_20261018/runs/confirmation.json')\n"
             "assert read('strict_four_20261018/runs/independent_audit.json')['passed']\n"
             "display(pd.DataFrame([{'方案':r['name'],'开发下降%':r['published']['development']['mean_gain_percent'],'后续下降%':r['published']['confirmation']['mean_gain_percent'],'六折下降%':r['published']['all']['mean_gain_percent'],'六折改善指标':r['published']['all']['metric_wins'],'六折改善区间':r['published']['all']['fold_wins'],'可升级':r['qualifies_upgrade']} for r in strict['candidates']]).round(6))"),
        md('## 纯LSTM：原始轨迹混合增强\n\n'
           '同一时刻配对小区，按相同系数混合历史、训练标签和身份嵌入。'
           '先混原始流量，再重算log、尺度、季节和网络统计，不能直接混归一化缓存。'
           '对称配对保留每时刻全网总量。它增加合成训练变化，不能增加真实独立日期。'
           '三个头×四种增强设置×三个固定更新点，共36个DEV候选。'),
        code("pure=read('lstm_mixup_20261018/runs/all_dev_results.json')\n"
             "assert read('distribution_20261018/pure_independent_audit.json')['passed']\n"
             "rows=[]\nfor r in pure:\n"
             "    x=r['comparisons']['bestpure']; control=r['comparisons']['matched_none']\n"
             "    rows.append({'配置':r['id'],'相对最佳纯模型下降%':x['mean_gain_percent'],'改善指标数':x['improved_metrics'],'相对同训练量控制下降%':control['mean_gain_percent']})\n"
             "display(pd.DataFrame(rows).sort_values('相对最佳纯模型下降%',ascending=False).head(10).round(5))\n"
             "print('冻结:',[r['id'] for r in read('lstm_mixup_20261018/runs/frozen.json')['candidates']])"),
        md('## 允许负系数的有界偏差修正\n\n'
           '新模型的预测与发布方案的差，可作为一个校正方向。固定截断该方向，再允许系数正负：'
           '`p=g+alpha*clip(g/(g+1e6)*(q-g),-0.5g,0.5g)+cal*g`。'
           '本次alpha范围±0.6、cal范围±0.005，所以预测仍在0.695g至1.305g之间。'
           '负系数可能抵消共同高估，也可能放大估计误差；必须检验，不能从代数上保证泛化。'
           '旧项目已有别的带符号分支，本轮特指固定Sundial专家与当前发布参考。'),
        code("signed=read('signed_sundial_20261018/runs/frozen.json')\n"
             "print('预先冻结顺序:',[r['name'] for r in signed['selected']])\n"
             "cp=P/'signed_sundial_20261018/runs/confirmation.json'\n"
             "if cp.exists():\n"
             "    conf=json.loads(cp.read_text(encoding='utf-8'))\n"
             "    display(pd.DataFrame([{'方案':r['name'],'六折相对发布下降%':r['published']['all']['mean_gain_percent'],**r['published']['all']['metric_gain_percent'],'可升级':r['qualifies_upgrade']} for r in conf['candidates']]).round(6))\n"
             "else: print('没有后续检验结果；不报告六折收益。')\n"
             "print('本轮推荐:',summary['recommended_candidate'])\n"
             "print('是否改变默认:',summary['default_changed'])"),
        md('## 复现与证据边界\n\n'
           '先运行仓库默认预测复现，再看各目录protocol、冻结文件和独立audit。'
           '训练权重与大型采样缓存位于可选history资源包，官方预训练权重按固定revision另外获取。'
           '这些窗口被反复用于研究；最终比赛泛化需要官方隐藏集验证。\n\n'
           '来源：[Time-MoE](https://github.com/Time-MoE/Time-MoE)、'
           '[点预测与评分函数](https://arxiv.org/abs/0912.0902)、'
           '[Mixup](https://arxiv.org/abs/1710.09412)、'
           '[带负权重的预测组合研究](https://arxiv.org/abs/2308.15384)。'),
    ]
    book.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
    nbf.write(book,OUT)
    NotebookClient(book,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbf.write(book,OUT)
    print('NOTEBOOK_EXECUTED',sum(c.cell_type=='code' for c in book.cells),str(OUT))

if __name__=='__main__':main()
