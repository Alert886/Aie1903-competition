"""Prove that the path-only compatibility repair preserves every available forecast."""
import numpy as np
import bridge_confirm as c
r=c.b.read(c.ROOT/'runs/path_repair.json');r['after_source_sha256']=c.b.sha(c.ROOT/'bridge_confirm.py')
checks=[];frozen=c.b.read(c.ROOT/'runs/frozen.json');manifest=c.b.read(c.ROOT/'confirmation_inputs.json')
for recipe in frozen['selected']:
    for seed in [42,1903,2026]:
        for origin in c.b.ALL+[1728]:
            if str(origin) not in manifest['models'][recipe['pure_candidate']][str(seed)]:continue
            saved=c.ROOT/f'runs/seed_predictions/{recipe["name"]}/{seed}/{origin}.npy'
            checks.append(float(abs(c.predict(recipe,origin,seed)-np.load(saved)).max()))
assert max(checks)==0
r.update(prediction_checks=len(checks),maximum_difference=max(checks));c.b.write(c.ROOT/'runs/path_repair.json',r)
print(r)
