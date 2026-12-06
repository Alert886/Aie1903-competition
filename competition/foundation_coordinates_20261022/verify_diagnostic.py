"""Recompute fixed post-freeze explanatory scores, without model selection."""
import numpy as np
import common as c

def main():
    c.guard()
    rows=c.read(c.ROOT/'diagnostics_after_freeze.json')['rows']
    for row in rows:
        method=row['method']
        native=c.ev.evaluate({o:c.point(method,o) for o in c.DEV})
        small=c.ev.evaluate({o:c.design(o,method)[0]+.01*c.design(o,method)[1][...,0] for o in c.DEV})
        for actual,key in [(native,'native_vs_champion'),(small,'fixed_one_percent_direction')]:
            np.testing.assert_allclose(actual['ratios'],row[key]['ratios'],rtol=0,atol=1e-12)
    print('PASS: fixed explanatory coordinate scores; no new candidates or CONF.')

if __name__=='__main__':main()
