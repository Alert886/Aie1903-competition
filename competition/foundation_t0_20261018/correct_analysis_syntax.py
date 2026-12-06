"""Retain frozen source; correct one missing quote before any score is computed."""
from pathlib import Path
import json,time,hashlib
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    assert not (ROOT/'runs/development.json').exists() and not (ROOT/'analysis_source_registration.json').exists()
    source=(ROOT/'fit_t0.py').read_text(encoding='utf-8');bad="G/f'{o}.npy]]";assert source.count(bad)==1
    source=source.replace(bad,"G/f'{o}.npy']]")
    source=source.replace("def guard():\n", "def guard():\n    a=read(ROOT/'analysis_source_registration.json');assert a['corrected_source_sha256']==c.sha(__file__) and a['source_registration_sha256']==c.sha(ROOT/'source_registration.json')\n",1)
    source=source.replace("created_unix=time.time(),protocol_sha256=", "created_unix=time.time(),analysis_source_registration_sha256=c.sha(ROOT/'analysis_source_registration.json'),protocol_sha256=")
    source=source.replace("guard();f=read(ROOT/'runs/frozen.json');assert", "guard();f=read(ROOT/'runs/frozen.json');assert f['analysis_source_registration_sha256']==c.sha(ROOT/'analysis_source_registration.json');assert")
    compile(source,'fit_t0_fixed.py','exec');path=ROOT/'fit_t0_fixed.py';assert not path.exists();path.write_text(source,encoding='utf-8')
    record=dict(created_unix=time.time(),reason='The confirmation input-list line had a missing closing string quote and prevented parsing before any DEV verification/search. Repair only syntax, add a hash guard; original frozen file retained unchanged.',original_source_sha256=sha(ROOT/'fit_t0.py'),corrected_source_sha256=sha(path),source_registration_sha256=sha(ROOT/'source_registration.json'),protocol_sha256=sha(ROOT/'protocol.json'),no_scores_read=True,model_inputs_and_selection_unchanged=True)
    (ROOT/'analysis_source_registration.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print('ANALYSIS_SYNTAX_CORRECTED',sha(path))
if __name__=='__main__':main()
