"""Seal this fixed-proposal result; no selection, training, or new prediction."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;P=R.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=read(R/'protocol.json');audit=read(R/'runs/independent_audit.json');conf=read(R/'runs/confirmation.json')
    assert audit['passed'] and audit['confirmation'] is not None and len(conf['candidates'])==1
    assert audit['protocol_sha256']==sha(R/'protocol.json') and audit['frozen_sha256']==sha(R/'runs/frozen.json')
    verification=read(R/'runs/model_verification.json');assert verification['passed'] and verification['CPU_only'] and not verification['CUDA_initialized'];assert len(verification['checks'])==4
    global_sha=sha(P/'structure_round_20261018/global_frozen.json');entry_sha=p['sources']['tabicl_actual_four_20261018/infer_cpu.py'];checks=[]
    for o in [576,1152,1439,1728]:
        native=P/'foundation_tabicl_20261018/runs/forecasts/lightgbm_raw_c576'/f'{o}.npy';meta=read(native.with_suffix('.json'))
        assert meta['sha256']==sha(native) and meta['entrypoint_sha256']==entry_sha and meta['entrypoint_protocol_sha256']==sha(R/'protocol.json') and meta['global_frozen_sha256']==global_sha
        assert meta['reload_first_cell_max_error']==0 and meta['future_mutation_all217_features_exact'];assert len(meta['feature_sha256'])==217
        checks.append(dict(origin=o,native_sha256=sha(native),metadata_sha256=sha(native.with_suffix('.json')),source_binding_verified=True))
    row=conf['candidates'][0];summary=dict(status='confirmation_completed',candidate=row['name'],upgrade_qualified=row['qualifies_upgrade'],one_percent_goal=row['one_percent_met'],post_DEV_exploration=True,independent_blind_validation=False,no_new_fits=True,original_optimizer_success=p['original_optimizer_success'],original_minimum_slack=p['original_minimum_slack'],target=row['target'],published=row['published'],official_csv=row['official_csv'],fixed_recipe=p['proposal']['coefficients'],source_bindings=checks,global_frozen_sha256=global_sha,confirmation_sha256=sha(R/'runs/confirmation.json'),audit_sha256=sha(R/'runs/independent_audit.json'),conclusion='The fixed proposal failed ALL6 acceptance; no upgrade and no additional tuning.' if not row['qualifies_upgrade'] else 'Qualifies within this branch; final publication follows the predeclared global order.')
    (R/'runs/delivery_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    v=row['published']['all'];g=v['metric_gain_percent'];lines=['<!-- COMPLETED_RESULT -->','## 已完成：未通过保留要求' if not row['qualifies_upgrade'] else '## 已完成：满足分支保留要求','',f"固定配方 `{row['name']}`，系数 `{p['proposal']['coefficients']}`。六折相对已发布方案平均误差降低 **{v['mean_gain_percent']:.9f}%**，仅 {v['metric_wins']}/5 项平均指标改善、{v['fold_wins']}/6 个窗口平均改善。",'','| 指标 | 相对已发布方案误差下降 |','|---|---:|']
    for key in ['MAE','RMSE','MAPE','M3','M6']:lines.append(f'| {key} | {g[key]:.9f}% |')
    lines+=['',f"正数为改善，负数为退步。相对旧目标平均降低 {row['target']['all']['mean_gain_percent']:.9f}%；未达到至少四项、过半窗口的要求，也未达到本次 1% 目标。保存的正式格式 CSV 仅为失败实验记录，不能当作推荐提交文件。",'', '四个新起点只运行 CPU 树模型；前缀替换与重复拟合检查通过，未初始化 CUDA。没有对未入选的 TabICL 做后续多种子推理，也不声称三种子稳定。','']
    path=R/'README.md';path.write_text(path.read_text(encoding='utf-8').split('<!-- COMPLETED_RESULT -->')[0].rstrip()+'\n\n'+'\n'.join(lines),encoding='utf-8')
    records=[]
    for path in sorted(R.rglob('*')):
        if not path.is_file():continue
        rel=path.relative_to(R)
        if path.name=='delivery_manifest.json' or path.suffix in ['.zip','.pyc'] or any(x=='__pycache__' or x.startswith('.!!!') for x in rel.parts):continue
        records.append(dict(path=rel.as_posix(),bytes=path.stat().st_size,sha256=sha(path)))
    out=R/'delivery_manifest.json';out.write_text(json.dumps(dict(status='closed_no_further_edits',files=records,file_count=len(records),upgrade_qualified=row['qualifies_upgrade'],one_percent_goal=row['one_percent_met'],summary_sha256=sha(R/'runs/delivery_summary.json'),input_dependency='foundation_tabicl_20261018/runs/forecasts/lightgbm_raw_c576 plus previous references; inputs bound in protocol and confirmation_binding',no_pretrained_checkpoint_needed_for_this_CPU_inference=True,historical_not_blind=True),ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print('FIXED_PROPOSAL_DELIVERY',len(records),sha(out))
if __name__=='__main__':main()
