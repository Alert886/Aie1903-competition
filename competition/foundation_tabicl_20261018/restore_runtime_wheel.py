"""Recover the pinned public PyPI wheel without accepting a newer package version."""
from pathlib import Path
import json,hashlib,urllib.request
ROOT=Path(__file__).resolve().parent
def main():
    protocol=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'));code=protocol['code']
    metadata=json.loads((ROOT/'research/pypi.json').read_text(encoding='utf-8'))
    record=next(x for x in metadata['urls'] if x['filename']==code['wheel'])
    assert record['digests']['sha256']==code['wheel_sha256'] and record['size']==code['wheel_bytes']
    dest=ROOT/'research'/code['wheel']
    if not dest.exists():
        url=record['url'];assert url.startswith('https://files.pythonhosted.org/')
        with urllib.request.urlopen(url,timeout=120) as response:data=response.read()
        assert len(data)==code['wheel_bytes'] and hashlib.sha256(data).hexdigest()==code['wheel_sha256']
        with dest.open('xb') as stream:stream.write(data)
    assert dest.stat().st_size==code['wheel_bytes'] and hashlib.sha256(dest.read_bytes()).hexdigest()==code['wheel_sha256']
    print('PINNED_RUNTIME_WHEEL_VERIFIED',dest.name,code['wheel_sha256'])
if __name__=='__main__':main()
