"""Fetch public course data at a fixed revision and verify the original experiment hashes."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = json.loads((ROOT / 'competition/data_sources.json').read_text(encoding='utf-8'))
    base = f"https://raw.githubusercontent.com/{source['repository']}/{source['revision']}/{source['directory']}"
    for name, metadata in source['files'].items():
        targets = [ROOT / 'competition' / project / 'data' / name for project in ['lstm_scratch', 'forecast']]
        for target in targets:
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != metadata['sha256']:
                raise FileExistsError(f'Local data differs; move it aside first: {target}')
        existing = next((target for target in targets if target.exists()), None)
        if existing:
            content = existing.read_bytes()
        else:
            with urlopen(f'{base}/{name}', timeout=60) as response:
                content = response.read()
        if len(content) != metadata['bytes'] or hashlib.sha256(content).hexdigest() != metadata['sha256']:
            raise ValueError(f'Official data differs from the experiment: {name}')
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(content)
        print(f'Verified {name}')


if __name__ == '__main__':
    main()
