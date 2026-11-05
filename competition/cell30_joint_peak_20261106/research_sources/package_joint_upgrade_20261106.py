"""Package selected joint model plus an explicit complete40-checkpoint archive."""
from pathlib import Path
import sys,json,shutil,hashlib,zipfile,tarfile
import numpy as np
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
import evaluate_joint_peak_20261106 as ev
import refine_joint_peak_20261106 as refine
OUT=ev.OUT;PACK=BASE/'work/cell30_joint_upgrade_release_20261106';NAME='joint300_meta_flow_clock_mean'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def copy(src,dst):
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def include(path,root):return path.is_file() and not any(p.startswith('.!!!') for p in path.relative_to(root).parts) and not path.name.endswith('.tmp')
def main():
    assert not (PACK/'manifest.json').exists()
    verified=ev.train.read(OUT/'upgrade_verification.json');assert verified['vs_published']['gate_passed']
    PACK.mkdir(parents=True,exist_ok=True)
    for o in ev.ORIGINS:
        folder=PACK/f'origins/{o}';folder.mkdir(parents=True,exist_ok=True)
        np.save(folder/'native_joint_quantiles.npy',ev.q_load(o,'joint',300))
        for loss in ['mean','minimax']:
            copy(OUT/f'tail_models/joint300_tailhead_{loss}/{o}.json',folder/f'tail_parameters_{loss}.json')
        copy(refine.OUT/f'models/{NAME}/{o}.json',folder/'meta_parameters.json')
        copy(refine.OUT/f'predictions/{o}/{NAME}.npy',folder/'expected_prediction.npy')
        if o!=336:
            for seed in ev.train.SEEDS:
                qfolder=OUT/f'quantiles/{o}/joint/step300/s{seed}';meta=ev.train.read(qfolder/'complete.json')
                assert meta['max_training_label']<o and meta['adapter_sha256']==sha(OUT/meta['adapter']/'adapter_model.safetensors')
                for file in ['adapter_config.json','adapter_model.safetensors']:
                    copy(OUT/meta['adapter']/file,PACK/f'adapters/{o}/s{seed}'/file)
                copy(qfolder/'complete.json',folder/f'joint_s{seed}_provenance.json')
        else:copy(OUT/f'controls/{o}/frozen_native32/complete.json',folder/'frozen_provenance.json')
    for name in ['plan.json','driver_runtime.json','smoke.json','evaluation_plan.json','evaluation.json','upgrade_verification.json','execution_state.json']:
        copy(OUT/name,PACK/'experiments/joint_training'/name)
    for name in ['plan.json','evaluation.json']:copy(refine.OUT/name,PACK/'experiments/refinement'/name)
    for name in ['plan.json','models.json']:copy(OUT/'upper_tail_ablation'/name,PACK/'experiments/upper_tail_ablation'/name)
    sources=['joint_peak_training_20261106.py','evaluate_joint_peak_20261106.py','refine_joint_peak_20261106.py','verify_joint_peak_upgrade_20261106.py','package_joint_upgrade_20261106.py']
    for name in sources:copy(BASE/'incoming'/name,PACK/'research_sources'/name)
    # Recover and retain the pre-smoke registered driver byte-for-byte; only later change was prefix I/O.
    current=(BASE/'incoming/joint_peak_training_20261106.py').read_text()
    original=current.replace("    prefix=OLD/f'round48_cell30_causal_state_20261104/prefix_{o}.csv'\n    assert pd.read_csv(prefix).shape==(o,31)\n", "    prefix=OUT/f'prefixes/prefix_{o}.csv';frame.iloc[:o].to_csv(prefix,index=False)\n")
    original=original.replace("    write(OUT/'driver_runtime.json',dict(source_sha256=sha(__file__),registered_source_sha256=read(OUT/'plan.json')['source_sha256'],\n       workers=jobs,infrastructure_amendment='Read immutable original prefix CSV instead of concurrent duplicate writes',model_config_changed=False))\n",'')
    assert hashlib.sha256(original.encode()).hexdigest()==ev.train.read(OUT/'plan.json')['source_sha256']
    (PACK/'research_sources/joint_peak_training_registered.py').write_text(original)
    previous=BASE/'work/cell30_guarded_candidate_release_20261106'
    ev.train.write(PACK/'metadata.json',dict(selected_model=NAME,primary=ev.PRIMARY,origins=ev.ORIGINS,trained_jobs=20,retained_checkpoints=40,
        selected_model_adapters=10,required_previous_bundle='cell30_guarded_candidate_20261106.zip',
        previous_archive_sha256='7f4d2f71d10cd373396985f8122f63dd05fa18b73316daf6d0bd50989336f0dd',
        previous_manifest_sha256=sha(previous/'manifest.json'),
        previous_release_tag='cell30-guarded-joint-ridge-20261106',
        selection='Maximum minimum five-metric gain among four recipes passing pooled-five and2/3 absolute-window gate; selection uses historical development data',
        winning_recipe='Joint30-target uniform300-step LoRA, two-seed mean, full21 quantiles, two8-parameter tail heads and18-parameter flow-clock nonnegative meta fusion',
        peak_sampling_result='25% peak-window sampling tested with matched budget; did not beat selected uniform joint training',
        upper_tail_result='95/99 tail information improves MAE/MAPE/300k versus matched no-upper-tail control, slightly worsens RMSE/1M; not an all-five improvement by itself',
        history_previously_explored=True,post_selection_development=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False))
    copy(refine.OUT/f'submissions/CELL30_REFINED_{NAME}.csv',PACK/'CELL30_JOINT_UPGRADE_RESEARCH.csv')
    manifest={str(p.relative_to(PACK)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(PACK.rglob('*')) if include(p,PACK)}
    ev.train.write(PACK/'manifest.json',manifest)
    archive=BASE/'artifacts/cell30_joint_upgrade_20261106.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in list(manifest)+['manifest.json']:z.write(PACK/name,name)
    Path(str(archive)+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    # Preserve all valid runs/checkpoints, but exclude duplicate Trainer final-save folders and host canaries.
    full=BASE/'artifacts/cell30_joint_peak_training_full_20261106.tar.gz'
    selected_files=[]
    for p in OUT.rglob('*'):
        if not include(p,OUT):continue
        parts=p.relative_to(OUT).parts
        if 'trainer' in parts:continue
        selected_files.append(p)
    with tarfile.open(full,'w:gz',compresslevel=3) as tf:
        for p in sorted(selected_files):tf.add(p,arcname='cell30_joint_peak_training_20261106_v1/'+p.relative_to(OUT).as_posix(),recursive=False)
        for p in sorted((PACK/'research_sources').glob('*.py')):tf.add(p,arcname='cell30_joint_peak_training_20261106_v1/research_sources/'+p.name,recursive=False)
    Path(str(full)+'.sha256').write_text(sha(full)+'  '+full.name+'\n')
    print(json.dumps(dict(selected_archive=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive)),
       full_training_archive=dict(path=str(full),bytes=full.stat().st_size,sha256=sha(full)),files=len(manifest)),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
