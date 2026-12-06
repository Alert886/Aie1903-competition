"""New official-format export; original frozen gate source and bare CSV stay unchanged."""
import csv,sys
import numpy as np
import gate as g
from predict_frozen import write_official
def main():
    f=g.frozen();result=g.read(g.ROOT/'runs/confirmation.json');data=g.c.Data();records=[]
    timestamps=data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist()
    for row in result['candidates']:
        path=g.PROJECT/row['predictions']['1728']['path']
        assert g.c.sha(path)==row['predictions']['1728']['sha256']
        values=np.load(path,allow_pickle=False);out=path.with_name('candidate_official.csv')
        write_official(out,values,timestamps,data.columns)
        with out.open(encoding='utf-8',newline='') as stream:rows=list(csv.reader(stream))
        assert rows[0]==['timestamp',*data.columns] and len(rows)==290
        assert [r[0] for r in rows[1:]]==timestamps and all(len(r)==218 for r in rows[1:])
        back=np.array([r[1:] for r in rows[1:]],dtype=np.float64)
        assert np.isfinite(back).all() and (back>=0).all() and np.allclose(back,values,rtol=1e-14,atol=1e-9)
        records.append(dict(name=row['name'],official_csv=dict(path=out.relative_to(g.PROJECT).as_posix(),sha256=g.c.sha(out),shape=[289,218],
            timestamp_first=timestamps[0],timestamp_last=timestamps[-1],float_format='%.10f',max_roundtrip_absolute=float(abs(back-values).max())),
            bare_values_csv=row['csv'],bare_csv_is_not_official_template=True))
    g.write(g.ROOT/'runs/official_exports.json',dict(frozen_sha256=g.c.sha(g.ROOT/'runs/frozen.json'),candidates=records,official_columns=['timestamp',*data.columns]))
    print('OFFICIAL_EXPORTS',[(x['name'],x['official_csv']['sha256']) for x in records],flush=True)
if __name__=='__main__':main()
