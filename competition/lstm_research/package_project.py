from pathlib import Path
import tarfile
root=Path(__file__).parent
destination=root/'runs/research_deployment.tar.gz'
destination.parent.mkdir(parents=True,exist_ok=True)
with tarfile.open(destination,'w:gz') as archive:
    for path in root.rglob('*'):
        if not path.is_file() or any(part in ['runs','__pycache__','.venv'] for part in path.relative_to(root).parts): continue
        archive.add(path,arcname=str(path.relative_to(root)))
print(destination)
