import numpy as np
exec(open('/home/claude/w/load.py').read())
R=U+'rounds/'
O=[861,1150,1439]
T={o:Y[o:o+289] for o in O}
ta=np.load(R+'weighted_r70_20261109/teammate_aligned.npz')
pp=np.load(R+'all5_1pct_and_rank1_20261114/exports/pair_predictions.npz')
src={
 'GPU1':(lambda o:ta[f'{o}_GPU1'],[127890.4981,553327.6034,512.4291,49.4130,41.5171]),
 'V2':(lambda o:ta[f'{o}_V2'],[128010.7275,553668.2255,422.4267,49.3337,41.4845]),
 'V5':(lambda o:ta[f'{o}_V5'],[128799.8793,562749.5159,219.0422,49.5387,41.2184]),
 'V12':(lambda o:ta[f'{o}_V12'],[128996.4972,563403.6921,175.8204,50.1830,41.2615]),
 'R70':(lambda o:ta[f'{o}_R70'],[127380.5978,556363.2156,580.2534,49.1858,41.3050]),
 'FOURCORE':(lambda o:np.load(R+'four_core_aggressive_20261112/predictions.npz')[f'{o}_candidate'],[130194.6385,556668.0633,1626.4745,43.9719,41.3316]),
 'AGGCORE':(lambda o:np.load(R+'aggressive_transfer_20261112/predictions.npz')[f'{o}_candidate'],[131008.4659,556873.1584,177.6269,51.9992,42.1659]),
 'M100K':(lambda o:pp[f'MASKED100K_SPECIALIST_{o}'],[128104.6475,559820.4895,287.3667,62.7300,37.7343]),
 'BALNAT':(lambda o:pp[f'BALANCED_NATIVE_{o}'],[127954.6112,553434.9655,509.6206,49.2759,41.4658]),
 'NCR':(lambda o:np.load(R+'native_causal_refine_20261117/selected_predictions.npz')[f'prediction_{o}'],[128564.3098,554265.8582,501.9669,48.9127,41.5168]),
}
def metrics(p,y):
    e=np.abs(p-y); pos=y>0
    m4=y>=1e4; m5=y>=1e5
    return np.array([e.mean(),np.sqrt((e**2).mean()),100*(e[pos]/y[pos]).mean(),100*(e[m4]/y[m4]).mean(),100*(e[m5]/y[m5]).mean()])
def pooled(f):
    P=np.concatenate([f(o) for o in O]); Yv=np.concatenate([T[o] for o in O]); return metrics(P,Yv)
