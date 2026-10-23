"""One-time packaging of independently verified fixed seasonal inputs."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from verify import reconstruct, ANCHOR, ORIGINS
from predict_frozen import predict

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    audit = json.loads((HERE/'parent_verification.json').read_text(encoding='utf-8'))
    assert audit['passed'] and audit['qualifies']
    values = pd.read_csv(PROJECT/'lstm_scratch/data/cell_217_train.csv').iloc[:, 1:].to_numpy(float)
    records = {}
    for origin in ORIGINS+[1728]:
        base = np.load(ANCHOR/f'{origin}.npy', allow_pickle=False)
        _, seasonal = reconstruct(values[:origin], origin, base)
        output = HERE/f'runs/seasonal_{origin}.npy'
        assert not output.exists(), output
        np.save(output, seasonal)
        np.testing.assert_array_equal(predict(base, seasonal, origin), np.load(HERE/f'runs/{origin}.npy'))
        records[str(origin)] = {role: dict(path=path.relative_to(PROJECT).as_posix(), sha256=sha(path)) for role, path in [
            ('base', ANCHOR/f'{origin}.npy'), ('seasonal', output), ('expected', HERE/f'runs/{origin}.npy')]}
    csv = HERE/'runs/candidate_official.csv'
    manifest = dict(origins=records, official_csv=dict(path=csv.relative_to(PROJECT).as_posix(), sha256=sha(csv)),
                    entrypoint_sha256=sha(HERE/'predict_frozen.py'), parent_verification_sha256=sha(HERE/'parent_verification.json'),
                    prefix_input_generation='Actual timestamp same-clock geometric mean, only rows before each origin',
                    legacy_phase_preserved=True, blind=False, goal_anchor=ANCHOR.relative_to(PROJECT).as_posix())
    path = HERE/'replay_manifest.json'
    assert not path.exists()
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('REPLAY_INPUTS_PACKAGED', len(records))


if __name__ == '__main__':
    main()
