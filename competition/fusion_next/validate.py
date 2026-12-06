"""Recompute frozen predictions, data boundaries and candidate validity independently."""
from support import *
from finalize import check_frozen,apply_recipe
from trees import extra
import pandas as pd


def main():
    frozen=check_frozen();data=Data();rows=[]
    changed=Data();changed.values[720:]*=100
    np.testing.assert_array_equal(extra(data.values[:720],720),extra(changed.values[:720],720))
    for selected in frozen['selected']:
        name=selected['name'];recipe=selected['recipe'];predictions={}
        for o in DEV+CONFIRM:
            aux=np.load(ROOT/f'runs/selected_tree/{o}/{recipe["member"]}.npy')
            predictions[o]=apply_recipe(recipe,current(o),aux,o)
            saved=np.load(ROOT/('runs/refit' if o in DEV else 'runs/confirmation')/name/f'{o}.npy')
            np.testing.assert_allclose(predictions[o],saved,rtol=1e-14,atol=1e-7)
        score=evaluate(predictions,DEV+CONFIRM)
        frame=pd.read_csv(ROOT/f'runs/experimental_final/{name}_candidate.csv')
        assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*data.columns]
        assert pd.DatetimeIndex(pd.to_datetime(frame.timestamp)).as_unit('ns').equals(data.timestamps[1728:].as_unit('ns'))
        assert np.isfinite(frame[data.columns]).all().all() and (frame[data.columns]>=0).all().all()
        rows.append({'name':name,'prediction_reconstruction_pass':True,'csv_valid':True,'metrics':score})
    write_json(ROOT/'runs/validation.json',{'future_perturbation_features_unchanged':True,'frozen_hashes_valid':True,'candidates':rows})
    print('FROZEN_PREDICTIONS_RECONSTRUCTED_AND_VALIDATED',len(rows),flush=True)


if __name__=='__main__':main()
