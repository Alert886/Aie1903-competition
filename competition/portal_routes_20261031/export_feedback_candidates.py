"""Package the feedback-stage candidates without changing any old submission."""
from common import *

def main():
    d=Data();out=ROOT/'submissions_20261101_feedback';out.mkdir(exist_ok=True)
    bridge=read(RUN/'robust_lstm_bridge_20261101/result.json')
    primary='robust_lstm_bridge_20261101' if bridge['adopt_vs_parent'] else 'paired_decision_20261101'
    report=read(RUN/primary/'result.json')
    comparison=report['vs_original'] if primary.startswith('robust') else report['comparison']
    choices=[(primary,comparison,f'{TRACK}_score_feedback_'+('four_metrics.csv' if TRACK=='cell30' else 'rebuilt_reference.csv'))]
    if TRACK=='cell30':
        folder='calendar_shrinkage_20261101/latest'
        choices.append((folder,read(RUN/folder/'result.json')['comparison'],'cell30_score_feedback_five_metrics.csv'))
    elif qualifies(bridge['vs_original'],6) and not bridge['adopt_vs_parent']:
        # Retain a higher-gain alternative without silently replacing its stronger parent.
        choices.append(('robust_lstm_bridge_20261101',bridge['vs_original'],
            'grid273_score_feedback_lstm_gain_rebuilt_reference.csv'))
    rows=[]
    for folder,r,name in choices:
        assert qualifies(r,6)
        p=np.load(RUN/folder/'prediction_1728.npy');dest=out/name;csv(d,p,dest)
        f=pd.read_csv(dest);assert f.shape==(289,CELLS+1)
        assert f.columns.tolist()==['timestamp',*d.columns]
        assert pd.DatetimeIndex(pd.to_datetime(f.timestamp)).equals(d.timestamps[1728:])
        assert f.notna().all().all()
        np.testing.assert_allclose(f[d.columns].to_numpy(),p,rtol=1e-12,atol=1e-8)
        rows.append(dict(filename=name,route=folder,comparison=r,sha256=sha(dest),
            reference_reproduced=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close'],
            official_score=None,reference='anti_overfit; Grid uses approximate rebuilt historical reference',
            warning='Previously exposed historical intervals. No official improvement guarantee.'))
    write(out/f'{TRACK}_summary.json',rows);print(TRACK,'FEEDBACK_EXPORT_PASSED',len(rows))

if __name__=='__main__':main()
