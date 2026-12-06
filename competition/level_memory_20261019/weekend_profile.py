"""Descriptive look at the only weekend day in training (Sunday 2024-12-01) versus weekdays."""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
train = pd.read_csv(P / 'lstm_scratch/data/cell_217_train.csv', parse_dates=['timestamp']).set_index('timestamp')
values = train.to_numpy(float)
days = {d: values[(train.index.normalize() == pd.Timestamp(d))] for d in
        ['2024-12-01', '2024-12-02', '2024-12-03', '2024-12-04', '2024-12-05']}
weekday = np.exp(np.mean([np.log(days[d]) for d in list(days)[1:]], axis=0))
sunday = days['2024-12-01']
level = np.log(sunday.mean(0)) - np.log(weekday.mean(0))
print('Sunday / weekday daily level, per cell: median %.3f, IQR %.3f..%.3f' % tuple(np.exp(np.percentile(level, [50, 25, 75]))))
for lo, hi in [(0, 72), (72, 144), (144, 216), (216, 288)]:
    r = np.log(sunday[lo:hi].mean(0)) - np.log(weekday[lo:hi].mean(0))
    print(f'hours {lo // 12:02d}-{hi // 12:02d}: median ratio {np.exp(np.median(r)):.3f}')
spread = [np.log(days[d].mean(0)) - np.log(weekday.mean(0)) for d in list(days)[1:]]
print('weekday-to-weekday level spread (sd of log ratio): %.3f; Sunday vs weekday sd: %.3f; Sunday median |log| %.3f vs weekday %.3f'
      % (np.std(spread), np.std(level), np.median(np.abs(level)), np.median(np.abs(spread))))
fri = values[(train.index >= '2024-12-06 18:00') & (train.index < '2024-12-06 23:00')]
thu = values[(train.index >= '2024-12-05 18:00') & (train.index < '2024-12-05 23:00')]
sat = values[(train.index >= '2024-11-30 23:00') & (train.index < '2024-12-01 00:00')]
wk23 = np.exp(np.mean([np.log(values[(train.index >= f'2024-12-0{d} 23:00') & (train.index < f'2024-12-0{d + 1} 00:00')]) for d in range(1, 6)], axis=0))
print('Friday 18-23h vs Thursday 18-23h median ratio %.3f' % np.exp(np.median(np.log(fri.mean(0)) - np.log(thu.mean(0)))))
print('Saturday 23h vs weekday-night 23h median ratio %.3f' % np.exp(np.median(np.log(sat.mean(0)) - np.log(wk23.mean(0)))))
