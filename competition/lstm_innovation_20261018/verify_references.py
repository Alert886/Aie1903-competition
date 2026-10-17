"""Verify evaluation-only caches against their pre-existing manifests."""
from innovation import ROOT,ALL,read_json,write_json,sha

def main():
    audit=read_json(ROOT/'resource_audit.json'); rows=[]
    for origin,row in audit['reference_predictions'].items():
        p=ROOT.parent/row['path'];assert sha(p)==row['sha256']
        rows.append(dict(reference='latest_fusion',origin=int(origin),sha256=row['sha256'],matched=True))
    folder=ROOT.parent/'lstm_accuracy_next';manifest=read_json(folder/'delivery_manifest.json')
    for origin in ALL:
        rel=f'runs/final/ensemble/equal_average/{origin}.npy';value=sha(folder/rel)
        assert value==manifest['files'][rel]
        rows.append(dict(reference='best_pure_lstm',origin=origin,sha256=value,matched=True))
    write_json(ROOT/'runs/reference_verification.json',dict(passed=True,rows=rows,
        note='Latest-fusion hashes were recorded before this search. Best-pure hashes match its older delivery manifest. No reference cache changed.'))
    print('REFERENCE_HASHES_VERIFIED',len(rows))

if __name__=='__main__':main()
