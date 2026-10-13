"""Explicit post-confirmation exploration: ONE fixed equal mean of two frozen objectives."""
import argparse,time
import core as c
import sys
sys.path.insert(0,str(c.ROOT))
import audit
import numpy as np
import pandas as pd
ROOT=c.ROOT;PARENT=c.PARENT
NAMES=['joint_all_g5_weakest_pooled','joint_all_g5_mean_pooled']

def register():
    assert not (ROOT/'objective_blend_protocol.json').exists()
    packet=c.read(ROOT/'audit_packet.json')
    c.write(ROOT/'objective_blend_protocol.json',{'created_unix':time.time(),'source_sha256':c.sha(__file__),
        'audit_packet_sha256':c.sha(ROOT/'audit_packet.json'),'joint_frozen_sha256':c.sha(ROOT/'runs/joint_frozen.json'),
        'candidate_names':NAMES,'weights':[.5,.5],'number_of_additional_candidates':1,
        'motivation':'The two DEV-frozen objectives have complementary aggregate MAPE/M3 signs. Test their predetermined equal mean; no weight grid or fitted coefficients in this add-on.',
        'confirmation_scores_already_read':True,'independent_validation':False,
        'selection_bias':'This hypothesis was proposed after seeing all6 confirmation results. It is exploratory historical evidence, not an independently validated improvement. Original audit and frozen outcomes preserved unchanged.',
        'retention':'Use same all5 mean, majority-origin and <=2% single deterioration rule. Compare with original frozen-stage candidates; prefer5 over4 then highest mean.',
        'automatic_submission':False})

def predict(o):
    protocol=c.read(ROOT/'objective_blend_protocol.json');assert protocol['source_sha256']==c.sha(__file__)
    assert protocol['audit_packet_sha256']==c.sha(ROOT/'audit_packet.json') and protocol['joint_frozen_sha256']==c.sha(ROOT/'runs/joint_frozen.json')
    packet=c.read(ROOT/'audit_packet.json');members=[]
    for name in NAMES:
        item=next(x for x in packet['candidates'] if x['name']==name);info=item['predictions'][str(o)];path=PARENT/info['path'];assert c.sha(path)==info['sha256']
        members.append(audit.load(path))
    return np.mean(members,axis=0)

def evaluate():
    assert not (ROOT/'delivery_selection.json').exists();out=ROOT/'runs/objective_blend/equal_average';out.mkdir(parents=True,exist_ok=True)
    ps={o:predict(o) for o in c.ALL+[1728]};data=c.Data()
    for o,p in ps.items():np.save(out/f'{o}.npy',p)
    df=pd.DataFrame(ps[1728],columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:]);df.to_csv(out/'candidate.csv',index=False)
    item={'name':'objective_equal_average','family':'objective_blend','seed':'mean','recipe_index':0,
        'frozen_path':'accuracy_seed_next/objective_blend_protocol.json','frozen_sha256':c.sha(ROOT/'objective_blend_protocol.json'),
        'exploratory_after_confirmation':True,
        'predictions':{str(o):{'path':(out/f'{o}.npy').relative_to(PARENT).as_posix(),'sha256':c.sha(out/f'{o}.npy')} for o in ps},
        'csv':{'path':(out/'candidate.csv').relative_to(PARENT).as_posix(),'sha256':c.sha(out/'candidate.csv')},
        'all_six':c.report(ps,c.ALL),'confirmation_only':c.report(ps,c.CONF),'diagnostics':audit.diagnostics(ps)}
    c.write(ROOT/'runs/objective_blend/result.json',item)
    packet=c.read(ROOT/'audit_packet.json');packet['original_audit_sha256']=c.sha(ROOT/'audit_packet.json')
    packet['original_frozen_stage_selected']=packet['selected'];packet['post_confirmation_exploration']=c.read(ROOT/'objective_blend_protocol.json')
    packet['candidates'].append(item);pool=[i for i in packet['candidates'] if i['all_six']['preferred_five']];tier='five'
    if not pool:pool=[i for i in packet['candidates'] if i['all_six']['fallback_four']];tier='four_fallback'
    chosen=max(pool,key=lambda i:i['all_six']['mean_gain_percent']) if pool else None
    packet['selected']=chosen['name'] if chosen else None;packet['selection_tier']=tier if chosen else 'retain_current'
    packet['selection_rule']='Original frozen-stage audit retained; ONE post-confirmation equal-objective exploration added. Historical selection, not independent validation.'
    if chosen:
        chosen_ps={o:audit.load(PARENT/chosen['predictions'][str(o)]['path']) for o in c.ALL}
        initial=PARENT/'lstm_scratch/runs/main/reference';manifest=c.read(initial/'manifest.json')
        paths={o:initial/f'fusion_{o}.npy' for o in c.ALL}
        for path in paths.values():assert c.sha(path)==manifest['files'][path.name]
        packet['selected_vs_initial_aligned']=audit.reference_report(chosen_ps,paths)
    c.write(ROOT/'delivery_selection.json',packet)
    rows=[{'candidate':i['name'],**{k:i['all_six'][k] for k in ['mean_gain_percent','mean_metric_wins','improved_origins','worst_single_deterioration_percent']},**i['all_six']['metric_gain_percent']} for i in packet['candidates']]
    pd.DataFrame(rows).to_csv(ROOT/'delivery_comparison.csv',index=False)
    print('EXPLORATORY_EQUAL_OBJECTIVES',item['all_six']);print('DELIVERY_SELECTED',packet['selected'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','evaluate']);a=p.parse_args();globals()[a.command]()
