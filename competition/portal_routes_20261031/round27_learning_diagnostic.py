"""Compare checkpoints on identical visible training windows and future history."""
from round27_specialists import *
def main():
    d=Data();rows=[]
    for task in ['mape','masked1m']:
        for seed in [42,1903]:
            for o in ORIGINS:
                runtime(seed);folder=OUT/f'lstm/{task}/s{seed}/{o}';ck=torch.load(folder/'weights300.pt',weights_only=True)
                cfg=core.Config(**ck['config']);bank=bank_for(d,o,cfg,task);model=Specialist(cfg,task).cuda()
                ids=torch.tensor(np.linspace(0,len(bank.origins)-2,8).astype(int),device='cuda');batch=bank.batch(ids);r=dict(task=task,seed=seed,origin=o)
                for step in [300,600]:
                    ck=torch.load(folder/f'weights{step}.pt',weights_only=True);model.load_state_dict(ck['state_dict']);model.eval()
                    with torch.inference_mode():loss=float(objective(model(batch),batch,task,bank.scales))
                    key=KEY[task];score=evaluate(d,o,np.load(folder/f'prediction{step}.npy'))[key]
                    r[f'step{step}']=dict(fixed_visible_training_loss=loss,historical_future_metric=score)
                r['training_better_future_worse']=bool(r['step600']['fixed_visible_training_loss']<r['step300']['fixed_visible_training_loss'] and r['step600']['historical_future_metric']>r['step300']['historical_future_metric'])
                rows.append(r);del bank,model;torch.cuda.empty_cache()
    summary={t:dict(runs=sum(r['task']==t for r in rows),train_better_future_worse=sum(r['task']==t and r['training_better_future_worse'] for r in rows)) for t in ['mape','masked1m']}
    write(OUT/'learning_diagnostic.json',dict(rows=rows,summary=summary,interpretation='Same 8 visible windows per origin/seed/task; historical future already exposed, not new holdout.'))
    print('LEARNING27',summary,flush=True)
if __name__=='__main__':main()
