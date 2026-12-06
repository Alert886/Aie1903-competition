"""Preserve both frozen candidates as experimental outputs without weakening the registered gate."""
from support import *
from finalize import check_frozen,selected_tree,apply_recipe
import pandas as pd


def main():
    frozen=check_frozen();data=Data();out=ROOT/'runs/experimental_final';out.mkdir(parents=True,exist_ok=True)
    aux={m:selected_tree(1728,m) for m in {x['recipe']['member'] for x in frozen['selected']}}
    audit={x['name']:x for x in read_json(ROOT/'runs/audited_summary.json')};rows=[]
    for selected in frozen['selected']:
        name=selected['name'];recipe=selected['recipe'];pred=apply_recipe(recipe,current(1728),aux[recipe['member']],1728)
        frame=pd.DataFrame(pred,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:])
        path=out/(name+'_candidate.csv');assert not path.exists();frame.to_csv(path,index=False)
        loaded=pd.read_csv(path);assert loaded.columns.tolist()==['timestamp',*data.columns] and loaded.shape==(289,218)
        assert np.isfinite(loaded[data.columns]).all().all() and (loaded[data.columns]>=0).all().all()
        np.testing.assert_allclose(loaded[data.columns],pred,rtol=1e-14,atol=1e-7)
        rows.append({'name':name,'file':path.name,'sha256':sha(path),'submitted':False,
            'aggregate_four_metric_pass':audit[name]['aggregate_four_metric_pass'],'strict_every_fold_pass':False,
            'status':'experimental retained output; previous best is not overwritten; see explicit metric-scope decision'})
    write_json(out/'candidates.json',rows);print('EXPERIMENTAL_CANDIDATES_SAVED',len(rows),flush=True)


if __name__=='__main__':main()
