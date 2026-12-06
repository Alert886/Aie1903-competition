"""Summarize provided portal scores; never fit a model to leaderboard feedback."""
from common import ROOT,read,write,np

def main():
    data=read(ROOT/'official_scores_20261101.json');report={}
    for track,versions in data['tracks'].items():
        rows=[]
        for name,reference in [('final_fusion','first'),('anti_overfit','first'),('anti_overfit','final_fusion')]:
            a=np.array(versions[name]['scores']);b=np.array(versions[reference]['scores']);g=100*(1-a/b)
            rows.append(dict(candidate=name,reference=reference,metric_gain_percent=dict(zip(data['metrics'],g.tolist())),
                mean_relative_gain_percent=float(g.mean()),metric_wins=int((g>0).sum())))
        report[track]=rows
    write(ROOT/'official_score_comparisons_20261101.json',report)
    for track,rows in report.items():
        for r in rows:print(track,r['candidate'],'vs',r['reference'],r['mean_relative_gain_percent'],r['metric_wins'])

if __name__=='__main__':main()
