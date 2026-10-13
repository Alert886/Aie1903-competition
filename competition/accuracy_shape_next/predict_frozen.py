"""Reproduce a frozen joint prediction from its hash-bound expert forecasts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joint

s = joint.s
b = s.b
ROOT = s.ROOT


def main(candidate, origin, output):
    joint.assert_registration()
    frozen = b.read(ROOT / 'runs/joint_frozen.json')
    confirmation = b.read(ROOT / 'runs/joint_confirmation.json')
    assert b.sha(ROOT / 'runs/joint_frozen.json') == confirmation['frozen_sha256']
    assert b.sha(ROOT / 'joint_confirmation_binding.json') == confirmation['binding_sha256']
    assert frozen['binding_sha256'] == b.sha(ROOT / 'joint_binding.json')
    binding = b.read(ROOT / 'joint_confirmation_binding.json')
    for item in binding['candidates']:
        assert b.sha(s.PARENT / item['upstream_frozen_path']) == item['upstream_frozen_sha256']
    recipe = next(r for r in frozen['selected'] if r['name'] == candidate)
    base, design, names, _ = joint.design(recipe['family'], recipe['groups'], origin, binding)
    assert names == recipe['feature_names']
    prediction = np.maximum(base + design @ np.array(recipe['coefficients']), 0)
    expected = np.load(ROOT / f'runs/joint_final/{candidate}/{origin}.npy', allow_pickle=False)
    # BLAS implementations on Windows/Linux can differ at floating-point rounding.
    np.testing.assert_allclose(prediction, expected, rtol=1e-12, atol=1e-8)
    assert prediction.shape == (289, 217) and np.isfinite(prediction).all()
    data = b.Data()
    frame = pd.DataFrame(prediction, columns=data.columns)
    frame.insert(0, 'timestamp', data.timestamps[origin:origin + 289])
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print('PREDICTION_RELOADED', candidate, origin, 'maximum_absolute_difference',
          float(np.abs(prediction - expected).max()), 'csv_sha256', b.sha(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--origin', type=int, default=1728, choices=b.ALL + [1728])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.candidate, args.origin, args.output)
