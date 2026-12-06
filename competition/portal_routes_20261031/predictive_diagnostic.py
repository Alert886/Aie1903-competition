import hashlib,json,numpy as np
from pathlib import Path
from common import ROOT,RUN,Data,CELLS,DEV
RANK=8;RIDGE=1.;OUTER=DEV
def blocks(history,clock,origin,leads):
    """Every lead uses this one fixed origin's history, never rolling labels."""
    assert len(history)==origin and origin>=288
    log_history=np.log1p(history[-288:]);mu=log_history.mean(0);sd=log_history.std(0).clip(.1)
    z=(log_history-mu)/sd
    summary=np.stack([z[-12:].mean(0),z[-72:].mean(0),z[-12:].std(0)],1)
    features=[]
    for lead in leads:
        assert lead%12==0 and 0<=lead<=276
        season=z[lead:lead+12].T # previous-day same clock, all strictly before origin
        known=np.broadcast_to(np.r_[clock[origin+lead+6],lead/288.],(CELLS,3))
        features.append(np.column_stack([season,summary,known]))
    return np.vstack(features),mu,sd

def sample(prefix,clock,origin,cutoff):
    leads=[h for h in range(0,288,12) if origin+h+12<=cutoff]
    assert leads
    x,mu,sd=blocks(prefix[:origin],clock,origin,leads)
    y=np.vstack([((np.log1p(prefix[origin+h:origin+h+12])-mu)/sd).T for h in leads])
    metadata=[dict(origin=origin,lead=h,label_start=origin+h,label_end_exclusive=origin+h+12) for h in leads]
    return x,y,metadata

def basis(matrix):
    eigenvalue,vectors=np.linalg.eigh((matrix+matrix.T)*.5)
    selected=vectors[:,-RANK:]
    return selected@selected.T,eigenvalue[::-1]

def evaluate(y,prediction,mean_y,projector,train_covariance):
    centered=y-mean_y;projected=centered@projector;error=prediction-y
    predicted_centered=prediction-mean_y
    return dict(total_standardized_log_MSE=float(np.mean(error**2)),
        total_R2_vs_training_mean=float(1-np.sum(error**2)/np.sum(centered**2)),
        projected_component_R2=float(1-np.sum((predicted_centered-projected)**2)/np.sum(projected**2)),
        train_target_variance_retained=float(np.trace(projector@train_covariance)/np.trace(train_covariance)),
        validation_target_energy_retained=float(np.sum(projected**2)/np.sum(centered**2)))

def main():
    output=RUN/'predictive_basis_diagnostic.json';output.parent.mkdir(parents=True,exist_ok=True)
    data=Data();rows=[]
    for outer in OUTER:
        pseudo=outer-289;prefix=data.values[:outer].copy()
        train=[sample(prefix,data.clock,origin,pseudo) for origin in range(288,pseudo,288)]
        x=np.vstack([v[0] for v in train]);y=np.vstack([v[1] for v in train])
        train_blocks=[b for v in train for b in v[2]]
        # Validation history is fixed at pseudo, even when later block labels
        # exist in this outer prefix. They are never fed back into features.
        vx,vy,val_blocks=sample(prefix,data.clock,pseudo,outer)
        assert len(val_blocks)==24 and val_blocks[-1]['label_end_exclusive']==outer-1
        training_times=[t for b in train_blocks for t in range(b['label_start'],b['label_end_exclusive'])]
        validation_times=[t for b in val_blocks for t in range(b['label_start'],b['label_end_exclusive'])]
        assert len(training_times)==len(set(training_times)) and max(training_times)<min(validation_times)
        assert len(set(validation_times))==288 and max(validation_times)<outer
        # The scaler and both bases are fitted only on training paired samples.
        mean_x=x.mean(0);scale_x=x.std(0).clip(1e-8);mean_y=y.mean(0)
        tx=(x-mean_x)/scale_x;test_x=(vx-mean_x)/scale_x;ty=y-mean_y;n=len(x)
        sxx=tx.T@tx/n;sxy=tx.T@ty/n;syy=ty.T@ty/n
        coefficient=np.linalg.solve(sxx+RIDGE*np.eye(x.shape[1]),sxy)
        pca,pca_eigen=basis(syy)
        predictable,predictable_eigen=basis(sxy.T@coefficient)
        result={}
        for name,projector in [('target_PCA',pca),('ridge_cross_covariance',predictable)]:
            prediction=mean_y+test_x@coefficient@projector
            result[name]=evaluate(vy,prediction,mean_y,projector,syy)
        train_leads=sorted({b['lead'] for b in train_blocks})
        rows.append(dict(outer_prefix=outer,pseudo_origin=pseudo,
            training_prediction_origins=sorted({b['origin'] for b in train_blocks}),
            training_origin_count=len(train),complete_training_blocks=len(train_blocks),training_cell_block_rows=len(x),
            validation_prediction_origins=[pseudo],validation_block_count=24,validation_cell_block_rows=len(vx),
            validation_hours=24,training_label_hours=len(training_times)/12,
            training_leads=train_leads,validation_leads=[b['lead'] for b in val_blocks],
            validation_leads_not_in_training=sorted(set(b['lead'] for b in val_blocks)-set(train_leads)),
            training_blocks=train_blocks,validation_blocks=val_blocks,
            label_overlap=False,validation_history_fixed_at_pseudo=True,validation_history_may_reuse_past_training_labels=True,
            skipped_289th_label=outer-1,comparison=result,
            cross_basis_vs_PCA_total_MSE_gain_percent=100*(1-result['ridge_cross_covariance']['total_standardized_log_MSE']/result['target_PCA']['total_standardized_log_MSE']),
            previous_day_seasonal_MSE=float(np.mean((vx[:,:12]-vy)**2)),
            PCA_eigenvalues=pca_eigen.tolist(),ridge_cross_covariance_eigenvalues=predictable_eigen.tolist()))
    result=dict(status='fixed_CPU_diagnostic_complete_no_model_candidate',rank=RANK,ridge_lambda=RIDGE,
        features=['12 previous-day clock-matched standardized log levels','recent12 mean','recent72 mean','recent12 SD','known future sine/cosine','lead/288'],
        normalization='Each sample uses only its own origin preceding288 log1p mean/SD (floor.1); X column scaler and Y centering fitted on paired training rows only.',
        fit='One full12-output ridge per split. Compare target PCA projector against top8 of Syx(Sxx+lambdaI)^-1Sxy; identical ridge coefficient used in both projected forecasts.',
        rows=rows,data_hashes=data.fingerprint,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        GPU_used=False,pretrained_or_teacher_outputs=False,hyperparameter_search=False,selected_basis=None,
        limitations=['11/23/35 hours of training target blocks are not independent days;Channels are correlated.',
            'Each validation split is only one24h trajectory; these validation intervals overlap across outer prefixes.',
            'Earliest split lacks13 validation leads in training; second lacks1, so extrapolation support differs.',
            'This diagnostic cannot isolate basis predictability from limited linear features or small temporal support, and does not justify a forecasting-model upgrade by itself.'])
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps([dict(outer=x['outer_prefix'],train_blocks=x['complete_training_blocks'],train_origins=x['training_origin_count'],gain=x['cross_basis_vs_PCA_total_MSE_gain_percent'],metrics=x['comparison']) for x in rows],indent=2),flush=True)
if __name__=="__main__":main()
