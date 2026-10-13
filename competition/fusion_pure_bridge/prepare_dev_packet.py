"""Extract only the authorized frozen DEV metadata; never inspect pure CONF artifacts."""
from pathlib import Path
import hashlib, json
ROOT=Path(__file__).resolve().parent
PURE=ROOT.parent/'lstm_pure_refine'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    target=ROOT/'pure_dev_packet.json';assert not target.exists()
    source=PURE/'runs/frozen.json';frozen=json.loads(source.read_text(encoding='utf-8'))
    assert frozen['selection_origins']==[720,864,1008]
    expected={'smooth64_q45@150','smooth64_absolute@150'}
    assert {row['name'] for row in frozen['selected']}==expected
    packet={'candidates':[],'source_frozen_sha256':sha(source),'only_origins':[720,864,1008]}
    for row in frozen['selected']:
        assert row['steps']==150 and row['config']['seed']==42
        predictions={str(o):str(PURE/f'runs/models/{row["config"]["name"]}/seed42/{o}/prediction0150.npy') for o in [720,864,1008]}
        for origin,path in predictions.items():assert sha(path)==row['prediction_sha256'][origin]
        packet['candidates'].append({'name':row['name'],'frozen_identity':{
            'name':row['name'],'config':row['config'],'steps':row['steps'],'source':frozen['source'],
            'protocol_sha256':frozen['protocol_sha256'],'frozen_sha256':sha(source)},
            'development_predictions':predictions,'prediction_sha256':row['prediction_sha256']})
    target.write_text(json.dumps(packet,ensure_ascii=False,indent=2),encoding='utf-8')
    print('DEV PACKET',[(r['name'],list(r['development_predictions'])) for r in packet['candidates']])


if __name__=='__main__':main()
