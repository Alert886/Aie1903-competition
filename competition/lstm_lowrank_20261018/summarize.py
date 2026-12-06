"""Fixed experimental evidence summary; no new selection or model training."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(n):return json.loads((ROOT/n).read_text(encoding='utf-8'))
def main():
    rows=read('runs/all_dev_results.json');f=read('runs/frozen.json');budget=read('runs/budget.json');audit=read('runs/audit_cuda.json')
    candidates=[x for x in rows if not x['diagnostic_only']];best=min(candidates,key=lambda x:x['comparisons']['bestpure']['mean_ratio'])
    histories=[read(str(p.relative_to(ROOT))) for p in (ROOT/'runs/models').glob('*/*/*/complete.json')]
    assert len(histories)==45
    losses=[{'config':m['identity']['config']['name'],'seed':m['identity']['config']['seed'],'origin':m['identity']['origin'],**h} for m in histories for h in m['history']]
    selected=[x['id'] for x in f['candidates']]
    geometry=read('runs/none_residual_geometry.json')['rows']
    geometry_by_step={str(step):{field:sum(x[field] for x in geometry if x['step']==step)/sum(x['step']==step for x in geometry) for field in ['mean_dimensionless_residual_energy','orthogonal_energy_fraction']} for step in [100,600]}
    report={'mechanism':'Past-window spatial residual regularization; unchanged full-dimensional normal-head LSTM',
            'selected':selected,'best_orthogonal_diagnostic_id':best['id'],'best_orthogonal_comparisons':best['comparisons'],
            'decision':'DEV candidate qualified; wait for parent CONF authorization' if selected else 'Empty freeze; stop at DEV, no CONF or full-data export',
            'rows':10,'eligible_candidates':4,'diagnostic_controls':6,'new_training_jobs':45,'checkpoints':90,'seed_means':30,
            'gpu_incremental_seconds':budget['charged_seconds'],'gpu_incremental_hours':budget['charged_seconds']/3600,
            'stage_elapsed_seconds_first_ledger_to_last_end':budget['events'][-1]['epoch']-(budget['events'][0]['epoch']-budget['events'][0]['seconds']),
            'ledger_scope':'Training loops plus CUDA reload/future-replacement audit; CPU feature construction and between-run bank preparation excluded. Elapsed interval additionally reported.',
            'cuda_reload_count':audit['count'],'cuda_reload_max_abs_error':max(x['reload_max_abs_error'] for x in audit['checks']),
            'all_future_modified_identical':all(x['future_modified_identical'] for x in audit['checks']),
            'peak_training_cuda_bytes':max(m['peak_cuda_bytes'] for m in histories),
            'actual_train_batch':'4 temporal windows x 217 canonical cells x 288 history points',
            'same_update_control':'All five arms use identical initialization, full-cell temporal samples, dropout stream, optimizer and 100/600 steps; PCA available but inactive in none.',
            'orthogonal_divisor':209,'isotropic_divisor':217,'primary_loss_and_penalty_units':'dimensionless normalized loss and dimensionless window-log-standardized residual energy',
            'loss_history':losses,'CONF_read':False,'official_csv_created':False,'external_predictions_read':False,
            'no_regularizer_prefix_geometry':geometry_by_step,
            'limits':'Three overlapping and historically exposed DEV windows; no blind-test or significance claim. Shared historical subspace is a soft prior, not proof of future predictability. No new post-result lambda/rank/steps.'}
    (ROOT/'runs/delivery_summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['selected','best_orthogonal_diagnostic_id','best_orthogonal_comparisons','gpu_incremental_seconds']}))
if __name__=='__main__':main()
