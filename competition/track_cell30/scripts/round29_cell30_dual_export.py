"""Export Cell30 for MAE/RMSE only; no portal access or other-metric selection."""
import os
os.environ['TRACK']='cell30'
os.environ['OPENBLAS_NUM_THREADS']='4'
from common import *
from scipy.ndimage import uniform_filter1d

OUT=ROOT.parent/'round29_cell30_dual_20261103'
ORIGINS=[576,720,864,1008,1152,1439];ALL=ORIGINS+[1728]
AMOUNTS=np.linspace(0,1,41)

def dual(y,p):
    e=p-y
    return np.array([np.mean(abs(e)),np.sqrt(np.mean(e*e))])

def select(scores,refs):
    ratios=scores/refs[None,...]
    # Both raw means AND mean fold-relative metrics must improve.
    eligible=np.all(scores.mean(1)<refs.mean(0),axis=1)&np.all(ratios.mean(1)<1,axis=1)
    assert eligible.any(),'No simultaneous MAE and RMSE improvement'
    return int(np.argmin(np.where(eligible,ratios.mean((1,2)),np.inf)))

def main():
    d=Data();aa={};refs=[];inputs=[]
    for o in ALL:
        source=ROOT.parent/f'round11_cell30_20261102/prepared/{o}.npz'
        reference=ROOT.parent/f'round28_cell30_20261103/prepared/{o}.npz'
        with np.load(source) as f:b=f['b'];q=f['timesfm_log']
        with np.load(reference) as f:r=f['b']
        z=np.clip(uniform_filter1d(np.clip(q-b,-.25*b,.25*b),25,axis=0,mode='nearest'),-.25*b,.25*b)
        aa[o]=(b,z,r)
        # Reconstruct the historical branch that won the complete-cache inventory.
        previous=ROOT.parent/f'round11_cell30_20261102/fixed/timesfm_log_smooth_0.5/prediction_{o}.npy'
        np.testing.assert_allclose(b+.5*z,np.load(previous),rtol=1e-12,atol=1e-7)
        inputs.append(dict(origin=o,source=source.relative_to(ROOT.parent).as_posix(),source_sha256=sha(source),
            reference=reference.relative_to(ROOT.parent).as_posix(),reference_sha256=sha(reference)))
        if o in ORIGINS:refs.append(dual(d.values[o:o+289],r))
    refs=np.array(refs)
    scores=np.array([[dual(d.values[o:o+289],aa[o][0]+a*aa[o][1]) for o in ORIGINS] for a in AMOUNTS])
    chosen=select(scores,refs);amount=float(AMOUNTS[chosen]);selected=scores[chosen];ratios=selected/refs
    sensitivity=[]
    for held in range(6):
        keep=np.arange(6)!=held;i=select(scores[:,keep],refs[keep]);ratio=scores[i,held]/refs[held]
        sensitivity.append(dict(held_origin=ORIGINS[held],chosen_amount=float(AMOUNTS[i]),ratios=ratio.tolist()))
    p=aa[1728][0]+amount*aa[1728][1]
    path=OUT/'cell30_MAE_RMSE_BEST_R29.csv';csv(d,p,path)
    tab=pd.read_csv(path);assert tab.shape==(289,31) and tab.columns.tolist()==['timestamp',*d.columns]
    assert pd.DatetimeIndex(pd.to_datetime(tab.timestamp)).equals(d.timestamps[1728:])
    np.testing.assert_allclose(tab[d.columns].values,p,rtol=1e-12,atol=1e-7)
    assert np.isfinite(tab[d.columns].values).all() and tab[d.columns].values.min()>=0
    write(OUT/'dual_selection.json',dict(objective='Equal mean fold-relative MAE and RMSE; both raw and relative means must improve',
        other_metrics_used_in_selection=False,reference='Round11',selected_amount=amount,
        candidate_amounts=AMOUNTS.tolist(),candidate_scores=scores.tolist(),reference_scores=refs.tolist(),
        mean_metrics=dict(zip(['MAE','RMSE'],selected.mean(0).tolist())),
        reference_mean_metrics=dict(zip(['MAE','RMSE'],refs.mean(0).tolist())),
        metric_gains_percent=dict(zip(['MAE','RMSE'],(100*(1-ratios.mean(0))).tolist())),
        dual_gain_percent=float(100*(1-ratios.mean())),fold_dual_gains_percent=(100*(1-ratios.mean(1))).tolist(),
        fold_metric_gains_percent=(100*(1-ratios)).tolist(),sensitivity=sensitivity,
        note='41-point post-selection search on repeatedly exposed overlapping history; sensitivity is not independent validation',
        formula='Round06 + amount * clip(mean_filter25(clip(TimesFM_log_median-Round06, +/-25% Round06)), +/-25% Round06)',
        csv=path.name,csv_sha256=sha(path),source_sha256=sha(__file__),inputs=inputs,
        old_branch_replayed_all_7_origins=True,csv_roundtrip_checked=True,automatic_submission=False))
    text=f'''# Cell30 MAE/RMSE 专项 CSV

文件：`{path.name}`。未提交比赛。

只按MAE和RMSE选型，其他三项不进入目标、约束或候选排序。先核对681组具有完整六折及正式预测的历史缓存，最佳双指标分支为旧Round11研究中的TimesFM log平滑修正，原比例0.5；再对同一方向比较0至1、步长0.025的41个比例。

选择标准：两项逐折相对误差等权平均最小，且MAE、RMSE的原始均值和逐折相对均值都优于当前Round11。最终比例为{amount:.3f}，一个文件同时对应两项结果，不拼接单项最低分。

|指标|Round11六折均值|本文件对应历史方案均值|逐折相对误差平均下降|
|---|---:|---:|---:|
|MAE|{refs[:,0].mean():.6f}|{selected[:,0].mean():.6f}|{100*(1-ratios[:,0].mean()):.6f}%|
|RMSE|{refs[:,1].mean():.6f}|{selected[:,1].mean():.6f}|{100*(1-ratios[:,1].mean()):.6f}%|

两项平均下降{100*(1-ratios.mean()):.6f}%，{int((ratios.mean(1)<1).sum())}/6区间双指标平均改善。单个区间不保证两项同时改善。全部历史已反复用于选型，41个比例也是这次按已有历史选择，不能把这些数值视作独立测试或官方成绩；真实参赛分数须评分后确认。去掉一折后的选型敏感性保存在dual_selection.json，不作为独立验证。

已核对原0.5分支七个起点计算一致，CSV为289行、30个小区加timestamp，列序及时间戳符合模板，预测有限非负，写入后回读一致。原综合CSV保持不变。

复现：在完整研究工作区运行`python portal_routes_20261031/round29_cell30_dual_export.py`。依赖numpy、pandas、scipy及记录的冻结预测输入；无需GPU重训。CSV选择日志保存了输入与文件哈希。
'''
    (OUT/'README.md').write_text(text,encoding='utf-8')
    print(json.dumps(dict(amount=amount,mean_metrics=selected.mean(0).tolist(),gains=(100*(1-ratios.mean(0))).tolist(),
        dual_gain=float(100*(1-ratios.mean())),fold_wins=int((ratios.mean(1)<1).sum()),csv=str(path)),ensure_ascii=False))

if __name__=='__main__':main()
