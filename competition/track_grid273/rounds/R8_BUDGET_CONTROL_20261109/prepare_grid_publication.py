import json,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
work=Path('E:/aie1903/grid273_r70_gpu_github_20261106')
out=work/'competition/track_grid273/rounds/R8_BUDGET_CONTROL_20261109';out.mkdir(parents=True,exist_ok=True)
for p in root.glob('*.py'):
    (out/p.name).write_text(p.read_text(encoding='utf-8'),encoding='utf-8',newline='\n')
(out/'README.md').write_text((root/'GRID273_BUDGET_REPORT.md').read_text(encoding='utf-8'),encoding='utf-8',newline='\n')
for name in ['V12_INDEPENDENT_VERIFICATION.json','V6_UNIFORM_BUDGET_REEVALUATION.json','BUDGET_FUSION_ENTRYPOINT.json','RUNTIME_VERSIONS.json','FULL_ARCHIVE_VERIFICATION.json','LOCAL_ARCHIVE_VERIFICATION.json']:
    p=root/name
    if p.exists():(out/name).write_text(json.dumps(json.loads(p.read_text()),indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
for src,name in [('r8_v5_budget_fusion/selection.json','selection.json'),('r8_v5_budget_fusion/plan.json','plan.json'),('r8_budget_aligned/AUDIT.json','r8_training_audit.json'),('r8_budget_aligned/PLAN.json','r8_training_plan.json'),('tree_training/TRAINING_MANIFEST.json','tree_training_manifest.json'),('tree_calendar_training/TRAINING_MANIFEST.json','tree_calendar_training_manifest.json'),('tree_fusion/TREE_FUSION_REPORT.json','tree_fusion.json'),('tree_calendar_fusion/TREE_FUSION_REPORT.json','tree_calendar_fusion.json')]:
    p=root/src
    if p.exists():(out/name).write_text(json.dumps(json.loads(p.read_text()),indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
result=dict(candidate='grid273_R70_R8_BUDGET_FUSION_V12.csv',sha256='e90a1559256c2f50e3aa20d201679b7056cd142414bcdc5bbaa03d4d230ebd46',official_result=None,
            previous_v6_official_result=None,formal_models_retrained=False,new_tree_trainings=40,new_lstm_trainings=3,new_lstm_checkpoints=9,
            independent_computation=True,independent_validation=False,release_tag='grid273-r8-budget-control-20261109')
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
print(out)
