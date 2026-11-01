"""Extract reviewed model mechanisms; omit legacy runners and dataset bindings."""
import ast,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;P=R.parent;V=R/'pure_vendor';V.mkdir(exist_ok=True)
header='import dataclasses,math,numpy as np,torch\nfrom torch import nn\nfrom torch.nn import functional as F\nimport scratch_core as acc\nfrom scratch_core import Bank as OriginalBank, Bank as PreviousBank, Config as PreviousConfig\nfrom common import CELLS,THRESHOLDS,KEYS\n'
spec={
 'shape':('lstm_shapelevel_next/shapelevel.py',['Config','components','Bank','Model']),
 'modular':('lstm_research/research/model.py',['Config','MatrixMemory','Block','Forecaster']),
 'bottleneck':('lstm_bottleneck_20261022/memory_bottleneck.py',['gaussian_kl','local_noise','MemoryBottleneckAttention','Model']),
 'event':('lstm_event_regime_20261023/event.py',['Bank','Model','loss_parts']),
 'alignment':('lstm_shape_time_20261020/alignment.py',['soft_shape_time','auxiliary','mixed_gradients']),
 'horizon':('lstm_horizon_gradient_20261022b/horizon.py',['horizon_surrogates','project_vectors','combine_gradients']),
 'joint':('lstm_joint_target_repr_20261023/joint.py',['JointTargetRepresentation','optimization_step']),
 'ssl':('lstm_refine_20261018/reconstruction.py',['Config','Bank','mask_patches','Model']),
 'skip':('lstm_skip_20261019/skip.py',['preserve_rng','ScaleSkip','DecoderSkip','encode','decode']),
 'mixup':('lstm_mixup_20261018/mixup.py',['matrix','augmented']),
 'refine':('lstm_pure_refine/refine.py',['Model']),
 'midband':('lstm_midband_next/midband.py',['group_reduce','group_bias','loss']),
}
manifest={}
for name,(source,names) in spec.items():
    s=(P/source).read_text(encoding='utf-8-sig');tree=ast.parse(s)
    chunks=[]
    for node in tree.body:
        if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names:
            begin=min([node.lineno]+[x.lineno for x in getattr(node,'decorator_list',[])])-1
            chunks.append('\n'.join(s.splitlines()[begin:node.end_lineno]))
    assert len(chunks)==len(names),(name,len(chunks),names)
    out=header+'\n\n'.join(chunks)+'\n'
    out=out.replace('nn.Embedding(217,','nn.Embedding(CELLS,').replace('nn.Linear(217,','nn.Linear(CELLS,')
    out=out.replace('np.log(3e5)','np.log(THRESHOLDS[0])').replace('math.log(1e6)','math.log(THRESHOLDS[1])')
    if name=='modular':out=out.replace('from common import CELLS','from dataclasses import dataclass,asdict\nfrom common import CELLS')
    if name=='event':out=out.replace("class Bank(acc.Bank):","RECIPES=['single_residual','event_all','event_selective']\n\nclass Bank(acc.Bank):")
    if name=='horizon':out=out.replace('def horizon_surrogates', 'GROUPS=[(0,96),(96,192),(192,289)]\n\ndef horizon_surrogates')
    if name=='joint':out=out.replace('class JointTargetRepresentation','from torch.nn.utils.parametrizations import orthogonal\n\nclass JointTargetRepresentation')
    if name=='mixup':
        out='import copy\nRECIPES=["none","random02","similar02","similar08"]\n'+out
        out=out.replace('(origin,217)','(origin,CELLS)').replace('np.eye(217','np.eye(CELLS').replace('108)','CELLS//2)').replace('permutation(217)','permutation(CELLS)').replace('range(217)','range(CELLS)')
    if name=='midband':
        out=out.replace('def group_reduce','base_loss=acc.loss\n\ndef group_reduce').replace("/b['y']","/b['y'].clamp_min(1)")
        out=out.replace("(b['y']<3e5)","(b['y']>0) & (b['y']<THRESHOLDS[0])").replace("b['y']>=3e5","b['y']>=THRESHOLDS[0]").replace("b['y']<1e6","b['y']<THRESHOLDS[1]").replace("b['y']>=1e6","b['y']>=THRESHOLDS[1]")
    ast.parse(out);(V/f'{name}.py').write_text(out,encoding='utf-8')
    manifest[name]={'legacy_source':source,'source_sha256':hashlib.sha256(s.encode()).hexdigest(),'definitions':names,'adaptation':'track-sized channels; track thresholds; runner/metrics replaced with current prefix-only protocol'}
(V/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('VENDORED',len(spec))
