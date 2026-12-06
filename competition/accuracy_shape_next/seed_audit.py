"""Diagnostic only: fixed joint weights under scratch-LSTM seed substitution."""
import argparse
import time
import numpy as np
import joint

s = joint.s
b = s.b
ROOT = s.ROOT
PARENT = s.PARENT


def register():
    target = ROOT / 'seed_audit_protocol.json'
    assert not target.exists() and not (ROOT / 'runs/joint_confirmation.json').exists()
    b.write(target, {
        'created_unix': time.time(), 'source_sha256': b.sha(__file__),
        'joint_frozen_sha256': b.sha(ROOT / 'runs/joint_frozen.json'),
        'seeds': ['42', '1903', '2026', 'equal_average'],
        'rule': 'Replace only scratch-LSTM frozen expert forecasts across ALL7. Keep fusion, shape, calibration, weights fixed. Diagnostic only; no refit, seed selection or promotion-rule change.',
        'confirmation_status': 'Root joint confirmation not yet evaluated. Separate fusion-route confirmation already disclosed.',
    })


def run():
    protocol = b.read(ROOT / 'seed_audit_protocol.json')
    assert protocol['source_sha256'] == b.sha(__file__)
    assert protocol['joint_frozen_sha256'] == b.sha(ROOT / 'runs/joint_frozen.json')
    joint.assert_registration()
    recipes = b.read(ROOT / 'runs/joint_frozen.json')['selected']
    rows = []
    bindings = []
    for seed in protocol['seeds']:
        binding = b.read(ROOT / 'joint_confirmation_binding.json')
        for item in binding['candidates']:
            if item['family'] != 'pure':
                continue
            for origin in b.ALL + [1728]:
                path = PARENT / f"lstm_midband_next/runs/final/{item['upstream_candidate']}/{seed}/{origin}.npy"
                item['predictions'][str(origin)] = {
                    'path': path.relative_to(PARENT).as_posix(), 'sha256': b.sha(path)}
        bindings.append({'seed': seed, 'binding': binding})
        for recipe in recipes:
            predictions = {}
            for origin in b.ALL + [1728]:
                base, design, names, _ = joint.design(recipe['family'], recipe['groups'], origin, binding)
                assert names == recipe['feature_names']
                prediction = np.maximum(base + design @ np.array(recipe['coefficients']), 0)
                if seed == '42':
                    expected = np.load(ROOT / f"runs/joint_final/{recipe['name']}/{origin}.npy")
                    np.testing.assert_array_equal(prediction, expected)
                predictions[origin] = prediction
            row = {'name': recipe['name'], 'seed': seed,
                   'all_six': s.report(predictions, b.ALL),
                   'confirmation_only': s.report(predictions, b.CONFIRM)}
            rows.append(row)
            print('FIXED_SEED_AUDIT', recipe['name'], seed, row['all_six']['current'], flush=True)
    b.write(ROOT / 'runs/seed_audit.json', {
        'results': rows, 'bindings': bindings, 'protocol_sha256': b.sha(ROOT / 'seed_audit_protocol.json'),
        'selection_unchanged': True, 'historical_not_blind': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['register', 'run'])
    args = parser.parse_args()
    globals()[args.command]()
