"""Package exact minimal existing inputs; no label changes or new data retrieval."""
import json
import numpy as np
from common import P,OLD,OS,EVAL,load


def main():
    _,_,team,native,balanced=load();compact={f'{o}_R70':team[f'{o}_R70'] for o in OS}
    compact.update({f'{o}_GPU1':team[f'{o}_GPU1'] for o in EVAL+[1728]})
    np.savez_compressed(P/'inputs/forecast_team.npz',**compact)
    np.savez_compressed(P/'inputs/native_mixture.npz',**native)
    np.savez_compressed(P/'inputs/balanced_parent.npz',**balanced)
    info={'old_round_commit':'112bae89d963305711d50eb821d8b3a0044401d3',
          'labels':'weekday_train.csv copied unchanged from existing authorized server /root/grid273_opt_20261114/inputs, Monday-Friday only',
          'forecast_team':'R70 all5 origins and GPU1 all4 available origins, extracted unchanged; R70_625 from old r66_extra_preds',
          'native':'Unchanged existing native_mixture, nine-model native quantile mixture; no re-fitting of source models',
          'balanced':'Unchanged existing native_predictions, formal output verified against original submitted CSV',
          'legacy_limit':'Native blend weights were previously selected on861/1150; source models and selections include legacy Sunday exposure. New prefix tests do not erase this.',
          'new_training_label_range':[290,1727]}
    (P/'inputs/provenance.json').write_text(json.dumps(info,indent=2));print('Frozen compact source inputs')


if __name__=='__main__':main()
