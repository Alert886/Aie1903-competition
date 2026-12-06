from pathlib import Path
import tarfile,hashlib,json
base=Path('/root/aie1903');project=base/'portal_routes_20261031'
assert 'SCORE_GUIDED_COMPLETE' in (base/'score_guided.log').read_text()
assert 'FEEDBACK_POST_COMPLETE' in (base/'feedback_finish.log').read_text()
dirs=['quantile_risk_20261101','causal_risk_fusion_20261101','distribution_decision_20261101','paired_decision_20261101','robust_lstm_20261101','robust_lstm_bridge_20261101','full_context_expert_20261101','full_context_expert_20261101_failed_layout']
paths=[p for p in project.iterdir() if p.is_file() and (p.suffix in ['.py','.md','.log'] or p.name.startswith('official_') or p.name.endswith('.lock.txt'))]
paths += [project/'submissions_20261101_feedback',project/'data']
paths += [project/'runs'/t/r for t in ['cell30','grid273'] for r in dirs if (project/'runs'/t/r).exists()]
archive=base/'score_feedback_20261101.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
 for p in paths:tar.add(p,arcname=str(p.relative_to(base)))
with archive.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
with tarfile.open(archive) as tar:names=tar.getnames()
report=dict(bytes=archive.stat().st_size,sha256=digest,checkpoints=sum(n.endswith('.pt') for n in names),arrays=sum(n.endswith('.npy') for n in names),entries=len(names))
(base/'score_feedback_archive.json').write_text(json.dumps(report,indent=2))
print(report,flush=True)
