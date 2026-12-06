"""Windows Unicode-path compatibility wrapper; frozen fitting code stays unchanged."""
from pathlib import Path
import sys
import diverse_run as run

OriginalBooster=run.lgb.Booster


def unicode_safe_booster(*args,**kwargs):
    if kwargs.get('model_file') is not None:
        kwargs['model_str']=Path(kwargs.pop('model_file')).read_text(encoding='utf-8')
    return OriginalBooster(*args,**kwargs)


if __name__=='__main__':
    run.lgb.Booster=unicode_safe_booster
    assert sys.argv[1] in ['train','confirm']
    getattr(run,sys.argv[1])()
