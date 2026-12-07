"""Build a verified research snapshot; prior V5 GPU weights stay in their release."""
import hashlib,json,tarfile,platform,sys
from importlib.metadata import version
from pathlib import Path
ROOT=Path('/ai/aie1903/work/grid273_r70_gpu_20261106')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    base=ROOT/'r8_v5_fusion_v6_20261107'
    assert (base/'independent_verification.json').exists()
    (base/'environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),
       packages={n:version(n) for n in ('torch','numpy','pandas','scipy','lightgbm','transformers','safetensors')}),indent=2)+'\n')
    files=[]
    for name in ('r8_source_20261107','r8_aligned_20261107','v5_reference_windows_20261107','r8_v5_fusion_v6_20261107'):
        files.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='archive_manifest.json')
    files.extend((ROOT/'input').glob('*.py'))
    files.extend(ROOT/'input/data'/n for n in ('grid_train.csv','grid_test.csv','grid_cell_membership.csv'))
    files.extend(ROOT/n for n in ('r8_aligned_20261107.log','r8_v5_fusion_v6_20261107.log',
        'grid_coverage_selected_20261107/frozen_selection.json','grid_coverage_selected_20261107/gpu_verification.json'))
    files=sorted(set(files))
    assert all(p.is_file() and not p.is_symlink() for p in files)
    manifest=dict(files={str(p.relative_to(ROOT)):sha(p) for p in files},
      self_contained_frozen_prediction_replay=True,
      r8_full_original_and_new_weights_included=True,
      v5_gpu_weight_dependency='https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-coverage-v5-20261107',
      v5_training_archive_sha256='955fb7a1066ceada1e17c9d2f194a14728590efdfb2fa4f86b7a2f2abd0f5e96',
      official_submission=False)
    mp=base/'archive_manifest.json';mp.write_text(json.dumps(manifest,indent=2)+'\n');files.append(mp)
    archive=ROOT/'grid273_r8_v5_fusion_v6_research_20261107.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=5) as tar:
        for p in files:tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    with tarfile.open(archive,'r:gz') as tar:
        assert len(tar.getmembers())==len(files)
        for member in tar.getmembers():
            assert member.isfile() and '..' not in Path(member.name).parts and not member.name.startswith('/')
            expected=sha(mp) if member.name==str(mp.relative_to(ROOT)) else manifest['files'][member.name]
            assert hashlib.file_digest(tar.extractfile(member),'sha256').hexdigest()==expected
    result=dict(archive=archive.name,sha256=sha(archive),bytes=archive.stat().st_size,members=len(files),
                all_members_read_back_and_hashed=True)
    (ROOT/'grid273_r8_v5_fusion_v6_archive.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
