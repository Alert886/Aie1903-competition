"""Export validated local candidates; does not contact the competition portal."""
from common import *

def main():
    d=Data();out=ROOT/'submissions_20261101';out.mkdir(exist_ok=True)
    options=[('complementary_fusion_20261101',f'{TRACK}_complementary_candidate.csv')]
    if TRACK=='cell30':options.append(('calendar_shrinkage_20261101/latest','cell30_calendar_candidate.csv'))
    records=[]
    replay=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
    for route,name in options:
        report=read(RUN/route/'result.json');r=report['comparison']
        if not qualifies(r,6):continue
        if not replay:name=name.replace('_candidate.csv','_rebuilt_reference_research.csv')
        p=np.load(RUN/route/'prediction_1728.npy');dest=out/name;csv(d,p,dest)
        frame=pd.read_csv(dest)
        assert frame.columns.tolist()==['timestamp',*d.columns] and len(frame)==289
        assert pd.DatetimeIndex(pd.to_datetime(frame.timestamp)).equals(d.timestamps[1728:])
        assert frame.notna().all().all()
        np.testing.assert_allclose(frame[d.columns].to_numpy(),p,rtol=1e-12,atol=1e-8)
        records.append(dict(filename=name,source_route=route,sha256=sha(dest),comparison=r,
            reference_csv_reproduced=replay,official_score=None,
            warning='Historical validation was previously exposed; hidden-test improvement is unverified.'))
    write(out/f'{TRACK}_candidate_summary.json',records)
    print(TRACK,'CSV_EXPORT_CHECKS_PASSED',len(records))

if __name__=='__main__':main()
