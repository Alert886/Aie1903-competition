"""Verify shared experiment sources, optional artifacts, and the final candidate."""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-only', action='store_true', help='Skip Release artifacts and public data checks')
    parser.add_argument('--profile', choices=['latest','history'], default='latest')
    args = parser.parse_args()
    sharing = json.loads((ROOT / 'competition/sharing_manifest.json').read_text(encoding='utf-8'))
    files = dict(sharing['git_files'])
    if not args.code_only:
        catalog=json.loads((ROOT / 'competition/artifacts.json').read_text(encoding='utf-8'))
        for bundle in catalog.get('bundles',[catalog]):
            if args.profile=='history' or bundle.get('profile','latest')=='latest':files.update(bundle['files'])
        data = json.loads((ROOT / 'competition/data_sources.json').read_text(encoding='utf-8'))['files']
        for project in ['forecast', 'lstm_scratch']:
            files.update({f'competition/{project}/data/{name}': meta for name, meta in data.items()})
    for name, meta in files.items():
        path = ROOT / name
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != meta['sha256'] or path.stat().st_size != meta['bytes']:
            raise ValueError(f'Changed file: {name}')
    catalog = json.loads((ROOT / 'competition/artifacts.json').read_text(encoding='utf-8'))
    candidate = ROOT / catalog.get('recommended_candidate', 'competition/accuracy_seed_next/runs/objective_blend/equal_average/candidate.csv')
    if not candidate.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Candidate path escapes repository')
    with candidate.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ['timestamp'] + [f'Cell_{i:03}' for i in range(1, 218)]
    assert len(rows) == 290
    for index, row in enumerate(rows[1:]):
        assert len(row) == 218
        assert datetime.fromisoformat(row[0]) == datetime(2024, 12, 6, 23) + timedelta(minutes=5 * index)
        assert all(math.isfinite(float(x)) and float(x) >= 0 for x in row[1:])
    print(f'Verified {len(files)} files and candidate shape 289 x (timestamp + 217 cells).')


if __name__ == '__main__':
    main()
