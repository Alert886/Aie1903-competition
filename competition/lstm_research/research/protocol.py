"""The expanded experiment matrix is declared before reading the final audit."""
from dataclasses import replace
from .model import Config

def matrix():
    full=Config()
    raw=replace(full,name='large_raw_256',lookback=144,patch=1,attention=False,revin=False,decomposition=False,spatial=False,multiscale=False)
    cases=[full,raw,replace(raw,name='large_raw_512',hidden=512),replace(raw,name='patch_direct',patch=12),
           replace(full,name='patch_24',patch=24),replace(full,name='history_144',lookback=144),
           replace(full,name='width_128',hidden=128),replace(full,name='width_512_depth_3',hidden=512,layers=3)]
    for field in ['attention','revin','decomposition','spatial','multiscale','seasonal']:
        cases.append(replace(full,name='without_'+field,**{field:False}))
    for loss in ['balanced','huber','frequency','pinball']:
        cases.append(replace(full,name='loss_'+loss,loss=loss))
    cases += [replace(full,name='strong_regularization',dropout=.25,weight_decay=1e-3),
              replace(full,name='masked_history',input_mask=.05),
              replace(full,name='batch_512',batch_size=512),replace(full,name='batch_1024',batch_size=1024),
              replace(full,name='bf16_full',precision='bf16'),
              replace(full,name='matrix_memory',kind='mlstm'),
              replace(full,name='matrix_memory_wide',kind='mlstm',hidden=512,layers=3),
              replace(full,name='patch_transformer_control',kind='transformer'),
              replace(full,name='patch_mixer_control',kind='mixer',multiscale=False)]
    return cases

SOURCES=[
    {'topic':'Patching with recurrent models','paper':'P-sLSTM, AAAI 2025','url':'https://arxiv.org/abs/2408.10006','code':'https://github.com/Eleanorkong/P-sLSTM','use':'patch embedding; do not claim full P-sLSTM reproduction'},
    {'topic':'Parallel matrix memory','paper':'xLSTM, NeurIPS 2024','url':'https://arxiv.org/abs/2405.04517','code':'https://github.com/NX-AI/xlstm','use':'independently implemented stabilized mLSTM memory; no official pretrained checkpoint'},
    {'topic':'Time and variable mixing','paper':'xLSTM-Mixer, NeurIPS 2025','url':'https://arxiv.org/abs/2410.16928','code':'https://github.com/mauricekraus/xLSTM-Mixer','use':'motivation for residual refinement and learned historical cell mixing'},
    {'topic':'Recent multiscale and cross-channel work','paper':'FusionTimePatch, AAAI 2026','url':'https://ojs.aaai.org/index.php/AAAI/article/view/40072','code':'https://github.com/Zhveh7/FTP','use':'motivation for testing local/global views; not a claimed full replication'},
    {'topic':'Instance normalization','paper':'RevIN, ICLR 2022','url':'https://openreview.net/forum?id=cGDAkQo1C0p','code':'https://github.com/ts-kim/RevIN','use':'window mean/std normalization with output inversion; no learned affine transform'},
    {'topic':'Channel-independent patches','paper':'PatchTST, ICLR 2023','url':'https://arxiv.org/abs/2211.14730','code':'https://github.com/yuqinie98/PatchTST','use':'small scratch patch-attention control; not the exact official architecture'},
    {'topic':'Frequency objective','paper':'FreDF, ICLR 2025; revised October 2026','url':'https://arxiv.org/abs/2402.02399','use':'fixed 0.2 frequency auxiliary loss; adapted objective'},
    {'topic':'Decomposition','paper':'xPatch, AAAI 2025','url':'https://arxiv.org/abs/2412.17323','code':'https://github.com/stitsyuk/xPatch','use':'motivates trend/residual streams; use observed-window moving averages'},
    {'topic':'MLP control','paper':'TSMixer, 2023','url':'https://arxiv.org/abs/2303.06053','code':'https://github.com/google-research/google-research/tree/master/tsmixer','use':'time/feature mixing control adapted to per-cell patch inputs'},
    {'topic':'Evidence against equating complexity with accuracy','paper':'DecompKAN, April 2026 preprint','url':'https://arxiv.org/abs/2604.23968','use':'considered; no spline/KAN module, since it does not isolate the recurrent question and the paper is a preprint'},
    {'topic':'GPU throughput','paper':'PyTorch performance tuning guide','url':'https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html','use':'measure bottlenecks; vectorized device-resident sampling; separately test larger batches'},
]

AMENDMENT={
    'reason':'User requested broader literature/GitHub research and larger, richer models before final evaluation.',
    'old_experiment':'Preserve all v1 results; stop its automatic final-audit stage.',
    'unchanged':['217 cells','no pretrained weights/teacher predictions/external training data','origins 720/864/1008','audit 1439 only after expanded selection','final 1728','48 cumulative GPU-hour cap'],
    'screening_epochs':15,'extend_top':4,'extended_max_epochs':100,'patience':12,
    'stability':'Best two recurrent configurations, seeds 42/1903/2026; compare with v1 candidates on development folds.',
    'confirmatory_ablations':'At the best v2 configuration, remove each active module with the same 100-epoch/early-stop policy; these diagnose mechanisms, not select a new post-hoc candidate.',
    'controls':'Transformer and MLP controls are reported separately; never renamed LSTM.',
    'not_adopted':{
        'longer_input_576':'No complete 576+289 training window exists before first development origin 720. Keep the agreed folds and complete windows.',
        'weekend_holidays_weather':'Only six training days, no supplied weather or complete weekly repetitions; avoid unsupported effects/external data.',
        'geographic_graph':'No verified physical adjacency; learned historical cell mixing is labeled statistical dependence.',
        'pretrained_TiRex_or_LLM':'Violates scratch-only training goal; existing foundation models remain comparison-only.',
        'all_modules_assumed_better':'All viable dimensions enter a predeclared comparison; benefits require ablation and historical validation.',
    },
}
