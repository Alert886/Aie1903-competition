import json
import numpy as np
from refine import load,directions,P,OS,H,score

y,base,native,pack,ch=load();fit=json.loads((P/'frozen_fits.json').read_text());pred=np.load(P/'predictions.npz');out={}
for o in [861,1150,1439]:
    b,d=directions(o,base,native,pack,ch);yy=y[o-290:o-290+H];p=pred[f'extended_guarded_{o}']
    w=np.array(fit['extended_guarded'][str(o)].get('deployed_weights',[0]*8));delta=p-b
    # Exact telescoping order attribution sums to total deltaMSE; fixed direction order.
    v=b.copy();parts=[]
    for j in range(8):
        vv=v+d[:,:,j]*w[j];parts.append(float(np.mean((vv-yy)**2-(v-yy)**2)));v=vv
    masks=[b<1e4,(b>=1e4)&(b<1e5),(b>=1e5)&(b<5e5),(b>=5e5)&(b<1e6),(b>=1e6)&(b<3e6),b>=3e6]
    bands=[float(np.mean(np.where(m,(p-yy)**2-(b-yy)**2,0))) for m in masks]
    out[str(o)]={'mse_change':float(np.mean((p-yy)**2-(b-yy)**2)),'direction_telescoping_mse_change':parts,'predicted_flow_band_mse_changes':bands,
                 'direction_initial_mse_derivative':[float(2*np.mean((b-yy)*d[:,:,j])) for j in range(8)]}
(P/'diagnosis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
