"""Secondary robustness views with each true timestamp counted once; never selection losses."""
from pathlib import Path
import numpy as np
import audit
s=audit.s;ROOT=s.ROOT;PARENT=s.PARENT;b=s.b

def main():
    entries=b.read(ROOT/'audit_packet.json')['candidates'];data=b.Data();rows=[]
    choices={}
    for rule in ['earliest_origin','latest_origin']:
        mapping={}
        for origin in (list(reversed(b.ALL)) if rule=='earliest_origin' else b.ALL):
            for h in range(289):mapping[origin+h]=(origin,h)
        times=np.array(sorted(mapping));assert len(times)==len(set(times))
        y=data.values[times];ref=np.stack([s.current(mapping[t][0])[mapping[t][1]] for t in times])
        rm=audit.metrics_independent(y,ref);choices[rule]={'unique_timestamps':len(times),'raw_forecast_time_rows':289*6,
            'time_start':str(data.timestamps[times[0]]),'time_end':str(data.timestamps[times[-1]]),
            'lead_mean':float(np.mean([mapping[t][1] for t in times]))}
        for item in entries:
            cache={o:np.load(PARENT/item['predictions'][str(o)]['path']) for o in b.ALL}
            for o in b.ALL:assert b.sha(PARENT/item['predictions'][str(o)]['path'])==item['predictions'][str(o)]['sha256']
            p=np.stack([cache[mapping[t][0]][mapping[t][1]] for t in times]);ratios=audit.metrics_independent(y,p)/rm
            rows.append({'name':item['name'],'rule':rule,'mean_gain_percent':float(100*(1-ratios.mean())),
                'metric_gain_percent':dict(zip(b.METRICS,(100*(1-ratios)).tolist())),'improved_metrics':int((ratios<1).sum())})
    b.write(ROOT/'runs/timestamp_audit.json',{'source_sha256':b.sha(__file__),'choices':choices,'results':rows,
        'interpretation':'Secondary aggregate-metric view, each timestamp counted once; earliest and latest origin deliberately span different forecast leads. Not an independent holdout, not a confidence interval, not a retuning or selection rule.'})
    print('TIMESTAMP_AUDIT',choices)

if __name__=='__main__':main()
