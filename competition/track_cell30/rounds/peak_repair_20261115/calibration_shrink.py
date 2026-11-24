"""Shrink calibration with one-day-equivalent prior, not a searched mixture ratio."""
import json
import numpy as np
import pandas as pd
from asymmetric import P,OLD,OS,H,EVAL,resolved,score,middle,summarize


def prediction(o,raw,calibrated):
    ix,ch=resolved(o)
    rows=sum(s>=625 for s,h in ch)
    weight=rows/(rows+288)  # same 1-day prior already used by Cell-bias shrinkage
    p=(1-weight)*raw+weight*calibrated
    return p,{'unique_resolved_calibration_rows':rows,'prior_rows':288,'calibrated_weight':weight,'max_calibration_target':max([i for i,(s,h) in zip(ix,ch) if s>=625],default=None)}


def main():
    plan={'arm':'one_day_calibration_shrink','calibrated_weight':'n_unique_resolved_rows_from_trained_event_forecasts/(n+288)',
          'prior':'One observed day, reused from earlier context/ridge shrinkage; counts timestamps, not Cell observations as independent dates',
          'construction':'Convex blend of already bounded raw-flow and calibrated-flow forecasts; same function at each origin and formal1728',
          'reason':'Full past-only calibration yields five positive pooled gains, but loses some prior MAPE/300k gain; stabilize a short calibration history without selecting a constant blend on outer scores.',
          'restriction':'Single fixed prior; no retry or sweep of pseudo-days/mixture weights after the result; windows remain reused, not blind.'}
    (P/'calibration_shrink_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));old=dict(np.load(P/'event_calibration_predictions.npz'));preds={};fits={}
    for o in OS:
        p,info=prediction(o,old[f'event_flow_protected_{o}'],old[f'event_calibrated_flow_{o}']);preds[f'one_day_calibration_shrink_{o}']=p;fits[str(o)]=info
    result={'plan':plan,'fits':fits,'candidates':summarize(preds,bank,y,['one_day_calibration_shrink'])}
    np.savez_compressed(P/'calibration_shrink_predictions.npz',**preds);(P/'calibration_shrink_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
