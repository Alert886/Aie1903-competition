"""Bounded second development sweep registered before new runs; no CONF access."""
import dataclasses, time
from pure_lstm import ROOT,Config,train,write_json,read_json
from evaluate_pure import screen,DEV

def main():
    path=ROOT/'runs/short_steps_registration.json'
    if not path.exists():
        rows=screen();assert len(rows)==36
        selected=[]
        for row in rows:
            if row['config_index'] in [r['config_index'] for r in selected]:continue
            cfg=dict(row['config']);cfg['name']+='_early'
            selected.append({'config':cfg,'config_index':row['config_index'],'chosen_from_development':row['name']})
            if len(selected)==4:break
        write_json(path,{'reason':'All original checkpoints start at300; later steps consistently worse. A bounded earlier-step check before any confirmation score is read.',
           'selection':'Top4 distinct original configurations by registered DEV rank; 75/150/225 steps only.', 'selected':selected,
           'created_epoch':time.time(),'development_origins':DEV,'confirmation_not_read':True})
    for row in read_json(path)['selected']:
        for origin in DEV:train(Config(**row['config']),origin,(75,150,225))

if __name__=='__main__':main()
