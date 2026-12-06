"""Write a concise result-led report from frozen records."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(n):return json.loads((ROOT/n).read_text(encoding='utf-8'))
def main():
    rows=read('runs/all_dev_results.json');s=read('runs/delivery_summary.json');b=next(r for r in rows if r['id']==s['best_orthogonal_diagnostic_id'])
    v=b['comparisons']['bestpure'];control=b['comparisons']['matched_no_regularizer'];iso=b['comparisons']['matched_isotropic']
    result='本轮冻结为空，停止于开发集；不读取CONF，不训练全量，不生成正式候选CSV。' if not s['selected'] else '已有开发候选冻结，尚未执行CONF；等待按固定配方继续确认。'
    lines=['# 纯LSTM：历史空间子空间正则', '',result,'',
       f"最好的正交候选（仅诊断，不代表入选）为 `{b['id']}`。相对当前最强纯组合 bestpure，平均相对误差改善 **{v['mean_gain_percent']:+.6f}%**，{v['improved_metrics']}/5项均值改善、{v['winning_windows']}/3窗口平均改善，最差单窗口单指标退步{v['worst_metric_regression_percent']:.6f}%。正数是误差下降，负数是变差。",'',
       f"同更新数的零正则对照改善{control['mean_gain_percent']:+.6f}%，同强度各向同性对照改善{iso['mean_gain_percent']:+.6f}%。这些是不同参照，不能把弱控制上的收益描述为超过最佳纯模型。",'',
       '无正则模型从100步到600步，预测修正的平均标准化能量从0.146升至0.225，其中正交方向能量占比从17.21%升至27.61%；它与继续训练后退步的现象相符，但不是因果证明。λ=0.3在600步相对零正则改善0.319586%，仍比bestpure差3.576711%，说明这个有限强度的约束没有解决整体泛化问题。原始只读诊断在`runs/none_residual_geometry.json`。','',
       '## 本轮改了什么','',
       '保留现有normal头LSTM及完整217维输出，只在训练目标中加入空间残差能量约束。每个训练窗口仅从自身过去288点计算rank8 PCA基底U；按历史log标准差缩放的预测修正R，被分为共享方向和正交方向R−U(UᵀR)。惩罚后者，推理时不用PCA，也不对输出硬压秩。', '',
       '正交惩罚按209=217−8维归一化，普通收缩按217维归一化。均使用原训练目标的可见标签掩码和覆盖权重；遮罩外位置不参与本轮惩罚。原normal似然、尺度支路、季节中心、模型容量和点预测转换保持不变。', '',
       '5种配方×3种子×3开发窗口，共45次随机初始化训练；固定100/600步保存90份权重。只有4种正交配方/步数组合的三种子预测平均参与筛选；6个零正则/各向同性控制行只解释机制。每步4个完整时间窗口，每个包含按官方列顺序排列的全部217个小区。匹配初始化、采样流、dropout流、AdamW、更新数。', '',
       '## 全部结果（DEV）','',
       '| 三种子平均配置 | 相对bestpure改善% | 改善均值数 | 胜出窗口 | 最差退步% | 相对零正则改善% |',
       '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        x=row['comparisons']['bestpure'];c=row['comparisons']['matched_no_regularizer']
        label=row['id'].replace('_three_seed_mean','')+('（控制）' if row['diagnostic_only'] else '')
        lines.append(f"| {label} | {x['mean_gain_percent']:+.6f} | {x['improved_metrics']} | {x['winning_windows']}/3 | {x['worst_metric_regression_percent']:.6f} | {c['mean_gain_percent']:+.6f} |")
    lines += ['', '主参照bestpure为`lstm_refine_20261018/runs/cache_final/head09_alpha0p25`；次参照pure9为`lstm_accuracy_next/runs/final/ensemble/equal_average`。全部逐折、逐指标、单种子以及5种参照详见`runs/all_dev_results.json`。本轮训练和筛选不读取外部模型预测。', '',
        '门槛同时要求至少4项均值改善、整体平均下降、至少2/3开发窗改善、全部单折单指标退步不超过2%；采用1e−8数值容差，5项均值优先，最多冻结1个。没有结果后扩rank、正则强度、步数、模型容量或调整种子权重。', '',
        '## 正确性、成本与局限', '',
        f"CPU核对零正则与旧训练路径两步权重及后继随机流一致，并验证PCA自身窗口边界、可见标签mask、第289步、梯度和保存重载。90份CUDA权重重载最大差{s['cuda_reload_max_abs_error']:.1f}，修改预测起点后全部数据所得预测均不变。独立NumPy审计重建30份种子平均，重算110组指标参照及冻结条件。", '',
        f"新增账本{s['gpu_incremental_seconds']:.3f}秒（{s['gpu_incremental_hours']:.6f} GPU小时）；计训练循环及CUDA审计。首训练循环起点到末审计结束总历时{s['stage_elapsed_seconds_first_ledger_to_last_end']:.3f}秒，额外包括批间Bank准备等开销。此前CPU特征构建不计GPU循环时间。峰值训练分配显存{s['peak_training_cuda_bytes']/2**20:.1f}MiB。依赖记录见`runs/local_environment.json`和`runs/remote_environment.json`。", '',
        '开发窗口720/864/1008重叠且历史已曝光，不是盲测，也不作显著性结论。PCA解释历史水平约75%，却只覆盖随后历史跨日修正约11%–13%，所以不采用硬低秩输出；共享结构不是未来可预测性的保证。报告`proposal.md`和`research/evidence.json`保留原始前缀诊断、旧实验去重与官方源码SHA。提案状态文字是登记前快照，执行状态以本README、注册和冻结记录为准。', '',
        '## 先看哪些文件', '',
        '- `output/jupyter-notebook/spatial-regularization.ipynb`：已执行的解释、全部结果、loss与逐窗图。',
        '- `protocol.json`、`runs/registration.json`、`runs/frozen.json`：固定范围、源码哈希和筛选结果。',
        '- `runner.py`、`regularizer.py`：训练及PCA正则；`evaluate.py`：固定筛选。',
        '- `runs/models/`：90份权重/预测和45份元数据；`runs/features/`：每折所有训练窗口的PCA缓存及原始字节哈希。',
        '- `runs/audit_cuda.json`、`runs/independent_metrics_audit.json`、`runs/delivery_checks.json`：验证证据。', '',
        '## 如何运行', '',
        '完整重训需要PyTorch、NumPy、Pandas以及注册中锁定的旧标准组件：`lstm_flatness_20261018`源码/协议/注册，`lstm_accuracy_next/accuracy.py`、`lstm_pure_next/pure_lstm.py`、`lstm_scratch/lstm_lab/core.py`及原训练/测试CSV。旧权重不参与新训练；评分另需6份旧纯DEV参考预测。Notebook还需nbformat、nbclient、matplotlib。', '',
        '在本目录运行；不要再次执行`evaluate.py register`，它属于首次登记操作。', '',
        '```bash',
        'python -B audit_results.py',
        f"python -B replay_mean.py --id {b['id']} --origin 720 --output /new/path/dev720.npy",
        'python -B runner.py audit --device cuda',
        'python -B make_notebook.py',
        '```', '',
        '`replay_mean.py`只需NumPy和本轮保存的预测/元数据，不读训练真值或外部模型，要求输出文件尚不存在。CUDA审计需要同样的运行环境；不承诺跨PyTorch/CUDA版本逐位一致。', '',
        '要从随机权重重训，应另建输入镜像，避免覆盖已冻结结果：', '',
        '```bash',
        'python -B prepare_reproduction.py --project-dir /new/project',
        'cd /new/project/lstm_lowrank_20261018',
        'python -B runner.py prepare',
        'python -B runner.py screen',
        'python -B runner.py audit --device cuda',
        'python -B evaluate.py select',
        '```', '',
        '镜像包含原始数据、锁定源码、历史纯基准DEV数组、CPU检查、已授权本轮范围及固定PCA缓存，排除全部新训练权重和结果。它不会自动提交比赛或上传GitHub。', '',
        '## 研究来源', '',
        '[Deep Factors（ICML 2019）](https://proceedings.mlr.press/v97/wang19k.html)与[DeepGLO作者仓库](https://github.com/rajatsen91/deepglo)提供全局/局部分工的依据。本轮仅适配已有PCA与子空间正则思想，不声称发明算法，也不是对两篇论文的完整复现。未下载或使用它们的数据、预训练权重。', '']
    (ROOT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':main()
