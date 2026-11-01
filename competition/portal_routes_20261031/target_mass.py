"""Sampling-mass diagnostic; no future scoring or model selection."""
from common import *

def describe(mass,o):
    x=mass[288:o];x=x/x.sum();u=1/len(x)
    return dict(min_to_uniform=float(x.min()/u),max_to_uniform=float(x.max()/u),cv=float(x.std()/x.mean()),
        recent144_mass=float(x[-144:].sum()),weighted_age=float(x@np.arange(len(x)-1,-1,-1)))

def main():
    result=[];d=Data()
    for o in DEV:
        origins=np.arange(288,o,6);grid=origins[:,None]+np.arange(289);visible=grid<o
        hw=len(origins)/visible.sum(0).clip(1);weights=visible*hw;den=weights.sum(1)
        occurrence=np.bincount(grid[visible],minlength=o)
        mass=lambda w:np.bincount(grid[visible],weights=w[visible],minlength=o)
        population=mass(weights/weights.sum())
        # Reproducible finite Monte Carlo of the actual four-window ratio.
        rng=np.random.default_rng(42+o);ids=rng.integers(len(origins),size=(100000,4));coefficient=np.zeros(len(origins))
        np.add.at(coefficient,ids.ravel(),np.repeat(1/den[ids].sum(1)/len(ids),4))
        expected=mass(weights*coefficient[:,None])
        unique=weights/occurrence[grid.clip(0,o-1)].clip(1);corrected=mass(unique/unique.sum())
        y=d.values[:o];groups={k:int(mask.sum()) for k,mask in [('positive',y>0),('low_threshold',y>=THRESHOLDS[0]),('high_threshold',y>=THRESHOLDS[1])]}
        result.append(dict(origin=o,windows=len(origins),occurrence_minmax=[int(occurrence[288:].min()),int(occurrence[288:].max())],
            global_population=describe(population,o),four_window_ratio_MC=describe(expected,o),inverse_occurrence_population=describe(corrected,o),
            raw_prefix_group_counts=groups))
    write(RUN/'target_mass_diagnostic.json',dict(rows=result,seed=42,MC_batches=100000,
        scope='Nominal target weights, not gradient influence or proof of an accuracy improvement.',future_labels_read=False))

if __name__=='__main__':main()
