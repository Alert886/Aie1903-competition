"""Explain the registered experiment and execute its result-only notebook."""
import json
from pathlib import Path
import numpy as np
import nbformat
from nbclient import NotebookClient
from sync_bundle import sha

ROOT=Path(__file__).resolve().parent


def read(name):return json.loads((ROOT/name).read_text(encoding='utf-8'))


def main():
    rows=read('runs/all_dev_results.json')
    frozen=read('runs/frozen.json')
    budget=read('runs/budget.json')
    assert read('runs/independent_audit.json')['passed'] and read('runs/composition_audit.json')['passed']
    actual=[r for r in rows if not r['diagnostic_only']]
    best=min(actual,key=lambda r:r['comparisons']['current_pure']['mean_ratio'])
    trajectories=[]
    for recipe in ['stochastic_zero','vib_1e3']:
        for step in [100,250]:
            hist=[]
            for seed in [42,1903,2026]:
                for origin in [720,864,1008]:
                    h=read(f'runs/models/{recipe}/{seed}/{origin}/complete.json')['history']
                    hist.append(next(x for x in h if x['step']==step))
            trajectories.append(dict(recipe=recipe,step=step,**{
                key:float(np.mean([x[key] for x in hist])) for key in ['main_loss','aux_loss','sigma_mean',
                'active_latent_dimensions','latent_mu_variance','auxiliary_ratio']}))
    summary=dict(status=frozen['status'],trained_runs=18,checkpoints=36,actual_DEV_candidates=2,
        selected=[x['id'] for x in frozen['candidates']],best_actual_DEV_candidate=best,
        GPU_seconds=budget['charged_seconds'],no_external_training_signal=True,
        current_pure_reference='lstm_paired_sampling_20261020/runs/final/iid_zero/equal_average',
        CONF_read=False,old_recommendation_changed=False,training_diagnostics=trajectories,
        conclusion='No candidate qualified; stop at DEV.' if not frozen['candidates'] else
                   'One fixed recipe qualified; confirmation requires a parent global freeze.')
    (ROOT/'delivery_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    table=['| 配方/更新数 | 相对当前纯冠军 | 相对同结构零 KL | 相对 pure9 | 改善指标/窗口 | 最差退步 |',
           '|---|---:|---:|---:|---|---:|']
    for row in rows:
        comp=row['comparisons'];x=comp['current_pure']
        table.append(f"| {row['id']} | {x['mean_gain_percent']:+.6f}% | {comp['matched_zero']['mean_gain_percent']:+.6f}% | "
                     f"{comp['pure9']['mean_gain_percent']:+.6f}% | {x['improved_metrics']}/5；{x['winning_windows']}/3 | {x['worst_regression_percent']:+.6f}% |")
    decision=('本轮为空冻结，未升级当前纯模型。停止于 DEV，没有读取本轮 CONF、训练正式起点或产生新比赛 CSV。'
              if not frozen['candidates'] else '本轮仅冻结一个 DEV 候选，尚未确认升级；固定 CONF 必须等父级全局冻结。')
    narrative=[]
    for row in actual:
        p=row['comparisons']['current_pure'];c=row['comparisons']['matched_zero']
        narrative.append(f"{row['step']} 步 VIB 相对当前纯冠军为 {p['mean_gain_percent']:+.6f}%，相对同结构零 KL 为 {c['mean_gain_percent']:+.6f}%；"
                         f"五项均值变化（正为改善）为 {json.dumps(p['metric_gain_percent'],ensure_ascii=False)}。")
    text=f'''# 纯 LSTM：压缩历史记忆的信息瓶颈

{decision}

直觉：只有六天历史时，模型可能记住窗口中的偶然细节。把每个 128 维历史记忆压成 32 维随机潜变量，并惩罚它偏离标准正态分布，尝试促使网络保留更容易泛化的历史信息。本轮参考 [Deep VIB（ICLR 2017）原论文](https://arxiv.org/abs/1612.00410)及[作者代码](https://github.com/alexalemi/vib_demo)，并查阅时间序列方向 [TimeSieve](https://arxiv.org/abs/2406.05036)及[作者实现](https://github.com/xll0328/TimeSieve)。这属于已发表机制的受控改编，不宣称发明新算法。没有下载其权重，也没有外部预测、数据或蒸馏。

{chr(10).join(table)}

正数表示五项相对误差平均下降，负数表示变差。结果只覆盖 DEV `[720,864,1008]`，不能当作六折结果。主参照是上轮 IID 三种子纯组合；pure9 是更早、更弱的纯组合。仅战胜随机噪声控制不足以升级当前冠军。

{chr(10).join(narrative)}

## 本轮具体改变

仅复用已冻结的结构和源码，所有新网络参数随机初始化，没有加载外部或旧网络权重。共享 LSTM 的多尺度历史编码器保持原样，输出 36 个 128 维记忆 token。每个 token 先经过无可学习仿射的 LayerNorm，再得到 32 维 `mu` 和 `log_sigma`；训练时采样 `z=mu+sigma*epsilon`，投影回 128 维，作为原交叉注意力的键和值。没有绕过此瓶颈的原始 memory 跳接。推理使用 `mu`，因此确定性且易于重载，但这只是后验均值代入近似，不等于精确后验预测期望。

季节基线、历史水平/波动、同类小区参考、小区身份和已知未来时钟仍从原 query 通道输入。这是**历史记忆通道的条件瓶颈**，不是全模型信息瓶颈。KL 也不是直接测得的完整模型互信息。该潜变量的 sigma 与原正态预测头的 sigma 是两个不同量。

辅助项为每 token 的 `0.5*sum(mu²+sigma²−1−2*log_sigma)`，对训练窗口、小区和 token 求平均，单位 nats。主损失仍是原来的正态似然及五指标归一化损失。唯一实际配方 beta=0.001，前 25 步线性升温；控制 beta=0。两臂具有相同结构、随机初始化、样本、dropout 和标准正态 epsilon 流，都计算主梯度及 KL 梯度，然后使用 `g_main+beta_t*g_KL`、裁剪 1.0、AdamW（lr=1e-4，wd=0.01）。学到的 sigma 可以不同，因此不能声称实际扰动幅度也始终相同。

每配方 3 种子 `42/1903/2026` × 3 开发起点，共 18 次训练；固定保存 100/250 步，实际候选 2 个，控制 2 行，最多冻结 1 个。训练标签严格在该折起点之前，未见的占位标签不能进入归一化、损失或梯度；第 289 步保留主监督并只用过去季节值。按已注册公式先平均三个种子的 normal 分量，再替换固定纯组合的 normal 槽位，最后用既有波动门控。其余成员与权重不变。

候选须同时满足：相对当前纯冠军至少 4 项均值改善、整体下降、至少 2/3 开发窗口改善、最坏单折单指标退步 ≤2%，容差 1e-8；且整体和多数窗口优于同一步数的零 KL 控制。5 项均值全改善优先，随后按总体、最坏项、更新数排序。未达门槛就停，不从控制组另选新候选，也不扩展网格。

## 验证与局限

解析 KL 与 `torch.distributions` 严格一致；局部 epsilon 不消费 dropout 的随机流；beta=0 更新与主梯度更新一致；所有未使用的 KL 参数梯度置零。CPU 已验证未来替换、遮罩占位值、289 步、梯度与小批学习。训练后 36 个权重逐一 CUDA 重载及未来替换，输出严格一致；三种子与门控公式另行复算。Windows/Linux 的 NumPy 指数运算允许极小浮点差，回放在验证公式后保留官方缓存字节，这和 CUDA 固定权重严格重载是两项独立检查。

初始化导入时曾发现本目录 `bottleneck.py` 与 pandas 可选依赖同名；首次模型运行、DEV 训练或评分前改为 `memory_bottleneck.py`，保留原快照和失败说明于 `revisions/import_name_conflict/`。这次修复不改变公式。因为控制网络也新增瓶颈，其训练轨迹不应与旧 IID 网络逐位匹配；严格的归因是本轮 VIB 对本轮零 KL，而实际升级判断仍对旧冠军。

`delivery_summary.json` 记录累计训练 KL、sigma、潜变量方差及活跃维度。这些是预注册诊断，不能在看结果后用来换 beta、latent 宽度或检查点。所有历史窗口均已曝光且重叠，不是独立盲测。本轮占用 {budget['charged_seconds']:.3f} 秒（{budget['charged_seconds']/3600:.6f} GPU 小时），包含训练和重载检查。

## 下载后先看

1. `output/jupyter-notebook/bottleneck.ipynb`：已执行的机制说明、结果和训练诊断。
2. `protocol.json`、`runs/registration.json`：固定设计和全部源码/数据/开发参考 SHA。
3. `runs/all_dev_results.json`、`runs/frozen.json`：完整 4 行结果与固定判定。
4. `runs/cpu_checks.json`、`runs/audit_cuda.json`、`runs/independent_audit.json`、`runs/composition_audit.json`：验证证据。
5. `runs/models/`、`runs/final/`：36 个权重、所有开发预测及固定组合。

保持项目目录关系，在工作副本从项目根目录执行：

```bash
python -B lstm_bottleneck_20261022/check_bottleneck.py
python -B lstm_bottleneck_20261022/checks.py
python -B lstm_bottleneck_20261022/audit.py
python -B lstm_bottleneck_20261022/audit_composition.py
python -B lstm_bottleneck_20261022/predict_frozen.py --candidate vib_1e3_step100 --origin 720 --out replay.npy
python -B lstm_bottleneck_20261022/delivery.py verify
```

审计命令会写审计文件，请保留原封存目录不变。NumPy-only 回放只验证已保存 DEV 预测，不冒充新的隐藏测试预测器。`runner.py screen` 与 `runner.py cuda_audit` 检查注册源和 GPU 授权，已有完整训练会核对并跳过；首次选择入口 `evaluate.py select` 不覆盖已有冻结。固定确认入口 `runner.py confirm_train/confirm_audit`、`evaluate.py confirm` 已实现，但必须非空冻结并绑定父级全局冻结才能调用。

依赖版本见 `runs/dependencies.json` 与 `runs/environment_cuda.json`；源与权重完整性见 `delivery_manifest.json`。未知 `.!!!` 文件和未列出扩展名在读取元数据之前排除。
'''
    (ROOT/'README.md').write_text(text,encoding='utf-8',newline='\n')
    path=ROOT/'output/jupyter-notebook/bottleneck.ipynb'
    nb=nbformat.read(path,as_version=4)
    nb.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
    nb.cells=[
        nbformat.v4.new_markdown_cell('# 纯 LSTM：历史记忆的信息瓶颈\n\n[Deep VIB](https://arxiv.org/abs/1612.00410) 的有限受控改编。只读取已保存结果，不训练、不评分 CONF。'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json, hashlib\nimport numpy as np\nimport pandas as pd\ncwd=Path.cwd().resolve()\nROOT=next(p for p in [cwd,*cwd.parents] if p.name=='lstm_bottleneck_20261022')\ndef read(p): return json.loads((ROOT/p).read_text(encoding='utf-8'))\nreg=read('runs/registration.json')\nfor p,h in reg['sources'].items(): assert hashlib.sha256((ROOT.parent/p).read_bytes()).hexdigest()==h\nprint('Registered source hashes verified:',len(reg['sources']))"),
        nbformat.v4.new_markdown_cell('## 机制与对照\n\n只压缩历史 memory：128→32→128，训练 z=μ+σε，推理用 μ。季节和时钟等 query 通道仍保留，不声称整个模型的互信息都受到瓶颈。KL 是对标准正态的 nats，不等于预测头的不确定性。两配方仅 beta 不同。'),
        nbformat.v4.new_code_cell("p=read('protocol.json')\nprint('DEV runs:',p['DEV_training_runs'],'; actual candidates:',p['actual_DEV_candidates'])\npd.DataFrame(p['recipes'])"),
        nbformat.v4.new_code_cell("checks=read('runs/cpu_checks.json')\nprint('Causal boundaries and reload:',checks['passed'])\nprint('Small-batch learning:',checks['small_batch_learning'])\nread('runs/bottleneck_cpu_checks.json')"),
        nbformat.v4.new_code_cell("rows=read('runs/all_dev_results.json')\ntable=[]\nfor row in rows:\n for reference,c in row['comparisons'].items():\n  table.append(dict(candidate=row['id'],reference=reference,gain_percent=c['mean_gain_percent'],metrics=c['improved_metrics'],windows=c['winning_windows'],worst=c['worst_regression_percent'],eligible=row['qualifies']))\npd.DataFrame(table)"),
        nbformat.v4.new_code_cell("folds=[]\nfor row in rows:\n for origin,ratio in zip([720,864,1008],row['comparisons']['current_pure']['ratios']):\n  folds.append(dict(candidate=row['id'],origin=origin,**dict(zip(['MAE','RMSE','MAPE','M3','M6'],100*(1-np.array(ratio))))))\npd.DataFrame(folds)"),
        nbformat.v4.new_code_cell("summary=read('delivery_summary.json')\npd.DataFrame(summary['training_diagnostics'])"),
        nbformat.v4.new_markdown_cell('上表是截至检查点的累计训练均值。KL 或训练误差下降本身不是泛化收益。活跃维度的阈值固定为 μ 在样本/token 上的方差 >1e-3；仅用作诊断，不据此改矩阵。'),
        nbformat.v4.new_code_cell("print('Freeze:',read('runs/frozen.json')['status'])\nprint('GPU seconds:',read('runs/budget.json')['charged_seconds'])\nprint('Independent audit:',read('runs/independent_audit.json')['passed'])\nprint('CUDA checkpoints:',read('runs/audit_cuda.json')['count'])\nprint('Composition audit:',read('runs/composition_audit.json')['passed'])\nprint('CONF read:',summary['CONF_read'])"),
        nbformat.v4.new_markdown_cell('决策同时比较当前纯冠军和匹配零 KL 控制。没有只挑某个种子或窗口，也不把相对更早 pure9 的收益解释为当前冠军升级。历史窗口已曝光且重叠。')]
    NotebookClient(nb,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(nb,path)
    print(json.dumps(dict(summary_sha256=sha(ROOT/'delivery_summary.json'),README_sha256=sha(ROOT/'README.md'),notebook_sha256=sha(path),code_cells=sum(c.cell_type=='code' for c in nb.cells))))


if __name__=='__main__':main()
