"""Seal a finite empty-freeze experiment without producing a misleading candidate CSV."""
from pathlib import Path
import sys,json,csv,hashlib,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    frozen=read(ROOT/'runs/frozen.json');audit=read(ROOT/'runs/independent_audit.json');dev=read(ROOT/'runs/development.json');runtime=read(ROOT/'environment_runtime.json')
    assert not frozen['selected'] and audit['passed'] and len(audit['all30_DEV'])==30
    rows=dev['candidates']+dev['controls'];assert len(rows)==30
    nonzero=[r for r in dev['candidates'] if r['coefficients'][0]>1e-8];assert len(nonzero)==1
    row=nonzero[0]
    with (ROOT/'runs/development_summary.csv').open('w',encoding='utf-8',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=['name','control','expert_weight','calibration','target_gain_percent','published_gain_percent','published_metric_wins','published_fold_wins','published_worst_single_percent','eligible'])
        writer.writeheader()
        for r in rows:writer.writerow(dict(name=r['name'],control=r['control'],expert_weight=0 if r['control'] else r['coefficients'][0],calibration=r['coefficients'][-1],target_gain_percent=r['target']['mean_gain_percent'],published_gain_percent=r['published']['mean_gain_percent'],published_metric_wins=r['published']['metric_wins'],published_fold_wins=r['published']['fold_wins'],published_worst_single_percent=r['published']['worst_single_deterioration_percent'],eligible=r['eligible_for_freeze']))
    native={r['name']:r['published'] for r in audit['native_DEV']}
    verify=read(ROOT/'runs/model_verification.json');assert len(verify['prefix_mutation_checks'])==len(verify['reloads'])==4
    assert all(x['actual_future_mutation_max_error']==0 for x in verify['prefix_mutation_checks']) and all(x['checkpoint_reload_max_error']==0 for x in verify['reloads'])
    stats=[read(p) for p in (ROOT/'runs/forecasts').rglob('*.json')];assert len(stats)==12
    summary=dict(outcome='empty_DEV_freeze',selected=[],promotion=False,CONF_run=False,final_run=False,candidate_CSV_created=False,original_target='accuracy_seed_next/runs/objective_blend/equal_average',published_reference='foundation_gate_20261018/runs/final/load1000000_all_exclude_M6',
        native_configuration_count=4,DEV_forecasts=12,quantiles_retained=21,fusion_fits=24,calibration_controls=6,zero_expert_weight_candidates=23,nonzero_ineligible_candidate=row,
        native_DEV_relative_published=native,parameters=runtime['parameters'],load_seconds=runtime['load_seconds'],maximum_recorded_peak_bytes=max(x['peak_bytes'] for x in stats),
        deterministic_repeat_and_reload_exact=True,all30_independent_metric_audit=True,default_unchanged=True,post_confirmation_exploration=True,independent_blind_validation=False,
        uncertainty='Only three overlapping, previously inspected development windows. Failure of these four finite configurations does not establish that every t0 setup is ineffective.',
        numerical_amendment='Before any score, fixed nondeterministic SDPA with deterministic MATH, TF32 off, CUBLAS_WORKSPACE_CONFIG=:4096:8. All configs rerun uniformly. No tolerance relaxation. Original unscored predictions archived.',
        syntax_correction='Original frozen fit_t0.py cannot parse due one missing quote in confirmation list. It is retained as evidence, not executable; use fit_t0_fixed.py. Syntax fix and hash guards registered before first score.',
        non_executable_frozen_source=['fit_t0.py'],hashes={name:sha(ROOT/name) for name in ['protocol.json','source_registration.json','analysis_source_registration.json','runs/frozen.json','runs/independent_audit.json','determinism_amendment.json']})
    write(ROOT/'delivery_summary.json',summary)
    native_lines='\n'.join('| '+name+' | '+' | '.join(f"{r['metric_gain_percent'][m]:+.4f}%" for m in ['MAE','RMSE','MAPE','M3','M6'])+' |' for name,r in native.items())
    gains=row['published']['metric_gain_percent']
    text=f'''# t0-gamma 有限对照：未找到合格升级

本轮按预登记的 **4 个输入配置、24 个融合拟合、6 个校准对照**完成。开发冻结为空，未运行确认区间、最终起点或创建新候选 CSV，当前已发布模型不变。

所有历史窗口此前已经反复查看，且有重叠。本轮属于后续探索，不是盲测；没有根据本轮确认结果改配方，因为没有进入确认阶段。

## 结论与比较口径

直接主参考是已发布的 `foundation_gate_20261018/runs/final/load1000000_all_exclude_M6`；同时约束原目标 `accuracy_seed_next/runs/objective_blend/equal_average`，不能只胜过较弱的原目标就升级。

24 个融合候选中，23 个新增专家权重回到零。唯一非零候选 `{row['name']}` 权重 `{row['coefficients'][0]:.12f}`、校准 `{row['coefficients'][1]:.12f}`，开发五误差平均仅降低 **{row['published']['mean_gain_percent']:.9f}%**。只有 RMSE（{gains['RMSE']:+.6f}%）和 M3（{gains['M3']:+.6f}%）改善；MAE、MAPE落在浮点平局，M6退步 {-gains['M6']:.6f}%。不满足至少四项实际改善，故未冻结。

下面是原生 t0 中位预测相对已发布融合的开发指标变化，正数为误差下降，负数为退步。这是失败解释，未据此增加配置或选择新分位数：

| 固定输入 | MAE | RMSE | MAPE | M3 | M6 |
|---|---:|---:|---:|---:|---:|
{native_lines}

本题 MAPE 明显不利，加入有限权重后也无法同时满足四项要求。这个结果只适用于登记的四种设置，不表示模型家族在其他数据或输入下无效。

## 固定模型与因果输入

- 官方模型：[`theforecastingcompany/t0-gamma`](https://huggingface.co/theforecastingcompany/t0-gamma)，revision `e08aee083778f1f32da4974c0a34276776a35c52`，Apache-2.0。
- 官方代码：[`tfc-t0`](https://github.com/theforecastingcompany/tfc-t0)，commit `5896313cf7a5da5e320a9070c2aff0f8fed79747`。PyPI `tfc-t0==0.6.0` 全部 Python 源码与该 commit 逐字节一致。官方明确要求0.6.0读取gamma的位置/缩放约定。
- 参数 {runtime['parameters']:,}，FP32，seed42；模型文件1,022,492,908字节，SHA256 `1603e255629be22ea45518b502f16c55d06821c7090a1a851673e779e9c245a6`。
- [`t0`论文](https://arxiv.org/abs/2609.24559)讨论利用过去与已知未来协变量；该版本论文介绍alpha/beta，不能将其中榜单数字当作本实验gamma成绩。
- 576步历史；uni为每小区独立序列，joint同时提供217个小区的过去值；各比较有/无日内sin、cos。时间特征来自时间戳，覆盖576过去+289未来；没有任何未来小区流量。
- 未来第1步正是origin，第289步是origin+288，和第1步相隔24小时。保留全部21分位输出 `[217,21,289]`，本轮只拟合q0.5。
- 官方四项预测设置固定开启：trim_leading_missing、symmetric_averaging、clip_nonnegative、snap_integers。无模型再训练。

## 协议与复现

DEV `[720,864,1008]`，只有冻结非空才允许CONF `[576,1152,1439]`和最终1728。融合为 `p=g+w*g/(g+1e6)*(q-g)+cal*g`，`w∈[0,0.6]`、`cal∈[-0.005,0.005]`。正则、保护指标子集、双参考2%护栏和1e-8比值容差见 `protocol.json`；实际至少四项均值改善、整体下降、多数区间获胜才合格。

在 `competition` 目录（本目录上级），恢复历史NPY后可直接独立审计：

```powershell
python foundation_t0_20261018/audit_t0.py
```

完整推理应使用单独实验副本及原固定协议/注册文件，避免覆盖冻结记录；Linux服务器环境准备和执行入口：

```bash
python foundation_t0_20261018/download_public.py
.venv-tirex2/bin/python foundation_t0_20261018/bootstrap_runtime.py
.venv-t0/bin/python foundation_t0_20261018/run_t0.py dev
.venv-t0/bin/python foundation_t0_20261018/fit_t0_fixed.py verify
.venv-t0/bin/python foundation_t0_20261018/fit_t0_fixed.py search
.venv-t0/bin/python foundation_t0_20261018/fit_t0_fixed.py freeze
```

环境只向新 `.venv-t0` 安装两个固定wheel，通过.pth只读复用既有Torch依赖；未升级旧环境。运行期/分析期版本分别保存于 `environment_runtime.json`、`environment_analysis.json`。权重、vendor、wheel和重复传输包不进入交付。

## 数值与源码修订记录

评分之前，带时间协变量的同一原输入在默认CUDA注意力下出现整数输出差异，重复平均绝对差约0.21、最大44；输入和参数未改动。`mutation_diagnosis.json`确认首次只有 `_time_index`缓存初始化，后续buffers不变。将所有四配置统一改为确定性算法、SDPA MATH、关闭TF32并固定CUBLAS工作区后重做，四配置未来突变和权重重载均 **逐字节一致**，末步误差0。没有放宽容差；最初未评分输出留在 `archives/pre_deterministic`，不会混入正式缓存。链式哈希见 `determinism_amendment.json`。

首次分析执行还发现确认文件清单缺一个引号，程序在评分前即解析失败。原冻结 `fit_t0.py`原样留档，它不是可执行入口；只修语法并补哈希守卫的入口是 `fit_t0_fixed.py`，绑定于 `analysis_source_registration.json`。不要对留档文件做自动格式化或替换。

## 交付证据

先看 `delivery_summary.json`、`runs/development_summary.csv`、`runs/frozen.json`和 `runs/independent_audit.json`。全部30拟合的规范五指标、重建公式、输入/输出哈希已独立复算；四配置12个开发原生预测全部保留。`runs/pre_inference_audit.json`、`runs/model_verification.json`保存前缀、时间映射、21分位和重新加载检查。

记录峰值显存最高 {summary['maximum_recorded_peak_bytes']/1024**3:.3f} GiB；这里的单次推理日志不是20次重复中位数/P95基准。因空冻结未做额外性能测试。GPU已释放，后续不再按此轮结果扩展搜索。
'''
    (ROOT/'README.md').write_text(text,encoding='utf-8')
    files={}
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or path.name=='manifest.json' or any(part in ['checkpoint','vendor','wheels','archives','__pycache__'] for part in path.relative_to(ROOT).parts) or path.suffix=='.zip' or path.name.startswith('.!!!'):continue
        files[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
    write(ROOT/'manifest.json',dict(created_unix=time.time(),files=files,excluded=['checkpoint','vendor','wheels','archives','__pycache__','*.zip','.!!!*'],outcome='empty_DEV_freeze',non_executable_frozen_source=['fit_t0.py']))
    print('DELIVERY_SEALED',len(files),'files',sha(ROOT/'manifest.json'))
if __name__=='__main__':main()
