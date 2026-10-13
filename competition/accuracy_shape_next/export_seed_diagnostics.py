"""Preserve all non-primary seed variants as exploratory artifacts, never promote."""
import numpy as np
import pandas as pd
import joint

s = joint.s
b = s.b
ROOT = s.ROOT


def main():
    joint.assert_registration()
    audit = b.read(ROOT / 'runs/seed_audit.json')
    protocol = b.read(ROOT / 'seed_audit_protocol.json')
    assert audit['protocol_sha256'] == b.sha(ROOT / 'seed_audit_protocol.json')
    assert protocol['joint_frozen_sha256'] == b.sha(ROOT / 'runs/joint_frozen.json')
    recipes = b.read(ROOT / 'runs/joint_frozen.json')['selected']
    decision_sha = b.sha(ROOT / 'runs/retention_decision.json')
    rows = []
    for entry in audit['bindings']:
        seed = entry['seed']
        if seed == '42':
            continue
        for recipe in recipes:
            folder = ROOT / f"runs/exploratory_seed_variants/{recipe['name']}/{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            predictions = {}
            for origin in b.ALL + [1728]:
                base, design, names, _ = joint.design(recipe['family'], recipe['groups'], origin, entry['binding'])
                assert names == recipe['feature_names']
                prediction = np.maximum(base + design @ np.array(recipe['coefficients']), 0)
                assert prediction.shape == (289, 217) and np.isfinite(prediction).all()
                np.save(folder / f'{origin}.npy', prediction)
                predictions[origin] = prediction
            previous = next(r for r in audit['results'] if r['name'] == recipe['name'] and r['seed'] == seed)
            report = s.report(predictions, b.ALL)
            for key in b.METRICS:
                np.testing.assert_allclose(report['current']['metric_gain_percent'][key],
                                           previous['all_six']['current']['metric_gain_percent'][key], atol=1e-10)
            data = b.Data()
            frame = pd.DataFrame(predictions[1728], columns=data.columns)
            frame.insert(0, 'timestamp', data.timestamps[1728:])
            path = folder / 'candidate.csv'
            frame.to_csv(path, index=False)
            rows.append({'name': recipe['name'], 'seed': seed, 'csv': path.relative_to(ROOT).as_posix(),
                         'csv_sha256': b.sha(path), 'all_six': report})
    assert decision_sha == b.sha(ROOT / 'runs/retention_decision.json')
    b.write(ROOT / 'runs/exploratory_seed_variants.json', {
        'results': rows, 'selection_unchanged': True, 'retention_decision_sha256': decision_sha,
        'status': 'All previously registered non-primary seed substitutions are saved after results are known. No refitting or best-seed promotion. Historical exploratory artifacts, not a new holdout result.',
        'export_source_sha256': b.sha(__file__),
    })
    print('EXPLORATORY_VARIANTS_SAVED', len(rows), 'primary selection unchanged')


if __name__ == '__main__':
    main()
