"""Replay the recovered seasonal candidate from verified frozen inputs on CPU."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict(base, seasonal, origin):
    hour = ((origin + np.arange(289)) % 288) * 5 / 60.
    peak = np.exp(-.5*((hour-10)/2.5)**2) + np.exp(-.5*((hour-19)/2.5)**2)
    peak = np.clip(peak / max(peak.max(), 1e-12), 0, 1)
    level = base.mean(axis=1)
    gate = peak * (level >= np.median(level))
    return np.maximum(np.expm1(np.log1p(base) + .08 * gate[:, None] *
                      (np.log1p(np.maximum(seasonal, 0)) - np.log1p(base))), 0) * .999


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.verify_only and not args.output:
        parser.error('Use --verify-only or --output <new.csv>')
    manifest = json.loads((HERE/'replay_manifest.json').read_text(encoding='utf-8'))
    assert sha(__file__) == manifest['entrypoint_sha256']
    formal = None
    for origin, record in manifest['origins'].items():
        arrays = {}
        for role in ['base', 'seasonal', 'expected']:
            item = record[role]
            path = PROJECT/item['path']
            assert path.resolve().is_relative_to(PROJECT.resolve())
            assert sha(path) == item['sha256'], path
            arrays[role] = np.load(path, allow_pickle=False)
            assert arrays[role].shape == (289, 217) and np.isfinite(arrays[role]).all()
            assert (arrays[role] >= 0).all()
        prediction = predict(arrays['base'], arrays['seasonal'], int(origin))
        np.testing.assert_array_equal(prediction, arrays['expected'])
        if origin == '1728':
            formal = prediction
    assert formal is not None
    item = manifest['official_csv']
    assert sha(PROJECT/item['path']) == item['sha256']
    columns = ['timestamp'] + [f'Cell_{i:03}' for i in range(1, 218)]
    frame = pd.DataFrame(formal, columns=columns[1:])
    frame.insert(0, 'timestamp', pd.date_range('2024-12-06 23:00', periods=289, freq='5min'))
    if args.output:
        assert not args.output.exists(), 'Refusing to overwrite an existing prediction file'
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.output, index=False)
        assert sha(args.output) == item['sha256']
    print('VERIFIED: seven origins, exact predictions, 289 x 217; not a from-scratch model inference benchmark.')


if __name__ == '__main__':
    main()
