"""Read-only capture of explicit project environments; excludes secrets and homes."""
from pathlib import Path
import subprocess,json,os,hashlib,tarfile,collections,platform,datetime,shutil
ROOT=Path('/root/aie1903');OUT=ROOT/'environment_handoff_20261101';OUT.mkdir(exist_ok=True)
def write(name,obj):
 (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2) if not isinstance(obj,str) else obj,encoding='utf-8')
def run(args):
 p=subprocess.run(args,text=True,capture_output=True);return dict(args=args,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
write('system.json',dict(captured_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),platform=platform.platform(),
 os_release=Path('/etc/os-release').read_text(),gpu=run(['nvidia-smi']),libc=run(['ldd','--version']),
 cpu=run(['lscpu']),disk=run(['df','-h',str(ROOT)]),processes=run(['ps','-eo','pid,args']),
 exclusions=['No SSH keys, passwords, tokens, shell history, or full environment variables captured.']))
probe=r"""import json,sys,sysconfig,platform,importlib.metadata as m,pathlib,torch
site=pathlib.Path(sysconfig.get_paths()['purelib']);own=[];effective=[];urls=[]
for collection,target in [(m.distributions(path=[str(site)]),own),(m.distributions(),effective)]:
 for d in collection:
  row=dict(name=d.metadata['Name'],version=d.version,location=str(d.locate_file('')));target.append(row)
  u=d.read_text('direct_url.json')
  if u:urls.append(dict(package=row['name'],source=json.loads(u)))
print(json.dumps(dict(executable=sys.executable,version=sys.version,site=str(site),sys_path=sys.path,own=own,effective=effective,direct_urls=urls,
 pth={p.name:p.read_text() for p in site.glob('*.pth') if p.stat().st_size<65536},
 torch=dict(version=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),available=torch.cuda.is_available(),
 architecture_list=torch.cuda.get_arch_list(),config=torch.__config__.show(),deterministic=torch.are_deterministic_algorithms_enabled()),
 key_imports={n:m.version(n) for n in ['torch','numpy','pandas','scipy','chronos-forecasting','timesfm']},platform=platform.platform())))"""
for name,folder in [('base','.venv'),('toto','.venv_toto')]:
 result=run([str(ROOT/folder/'bin/python'),'-c',probe]);assert result['returncode']==0,result
 info=json.loads(result['stdout']);assert not info['direct_urls'], 'Review direct source URLs before publishing.'
 info['pyvenv_cfg']=(ROOT/folder/'pyvenv.cfg').read_text();write(name+'.json',info)
 packages={d['name'].lower().replace('_','-'):d['version'] for d in info['own']}
 write(name+'.requirements.txt','\n'.join(f'{n}=={v}' for n,v in sorted(packages.items()))+'\n')
 print(name,info['version'].split()[0],info['torch']['version'],len(packages),flush=True)
models=json.loads((ROOT/'models/sources.json').read_text())
models.append(dict(repo='Datadog/Toto-2.0-2.5B',name='toto25b',revision='51a2812bbe449437c01b79c0e425ed578f335f5b'))
for model in models:
 folder=ROOT/('portal_routes_20261031/models/toto25b' if model['name']=='toto25b' else 'models/'+model['name']);files=[]
 for p in sorted(folder.rglob('*')):
  if not p.is_file() or '.cache' in p.parts:continue
  files.append(dict(path=p.relative_to(folder).as_posix(),bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()))
 model.update(directory=str(folder.relative_to(ROOT)),files=files)
write('foundation_models.json',models);print('model manifests captured',flush=True)
# Check the actual four-stage backup chain; include any project-file delta.
archives=['generalization_complete_20261101.tar.gz','score_feedback_20261101.tar.gz','round05_20261101.tar.gz','round06_20261101.tar.gz']
covered={};archive_info=[]
for name in archives:
 file=ROOT/name
 with tarfile.open(file,'r:gz') as a:
  for member in a:
   if member.isfile():covered[member.name.removeprefix('./')]=(member.size,member.mtime)
 archive_info.append(dict(name=name,bytes=file.stat().st_size,sha256=hashlib.file_digest(file.open('rb'),'sha256').hexdigest()))
write('existing_archives.json',archive_info);print('backup chain inventoried',flush=True)
inventory=[];delta=[];excluded={'models','.git','.cache','__pycache__','environment_handoff_20261101'}
for name in ['portal_routes_20261031','portal_cell30_20261031']:
 for current,dirs,files in os.walk(ROOT/name):
  dirs[:]=[d for d in dirs if d not in excluded]
  for filename in files:
   p=Path(current)/filename;relative=p.relative_to(ROOT).as_posix();st=p.stat();entry=covered.get(relative)
   changed=entry is None or entry[0]!=st.st_size or st.st_mtime>entry[1]+.001
   inventory.append(dict(path=relative,bytes=st.st_size,delta=changed))
   if changed:delta.append(p)
write('project_inventory.json',inventory)
write('delta_manifest.json',[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in delta])
# Preserve small launch scripts/logs and lock files outside the projects.
small=OUT/'server_records';small.mkdir(exist_ok=True)
for p in ROOT.iterdir():
 if p.is_file() and p.suffix in ['.txt','.log','.sh','.py','.json'] and p.stat().st_size<5_000_000:shutil.copy2(p,small/p.name)
write('capture_status.json',dict(project_files=len(inventory),delta_files=len(delta),delta_bytes=sum(p.stat().st_size for p in delta),
 checkpoint_count=sum(p['path'].endswith('.pt') for p in inventory),array_count=sum(p['path'].endswith('.npy') for p in inventory),
 virtualenv_binaries_copied=False,foundation_weights_copied=False))
print('CAPTURE_COMPLETE',len(inventory),len(delta),sum(p.stat().st_size for p in delta),flush=True)
