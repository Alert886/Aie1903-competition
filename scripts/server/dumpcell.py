import numpy as np, glob
out={}
for f in ['experts_cell.npz','experts_fm_cell.npz','experts_fmt0_cell.npz','experts_val_cell.npz','xcov_cell.npz','xcov2_cell.npz','xcov3_cell.npz','moe2_cell.npz','moeseg2_cell.npz','wkcov2_cell.npz','moesun20_cell.npz']:
    try: z=np.load('/ai/aie1903/work/cl_opt/'+f)
    except Exception as e: print('skip',f,e); continue
    print(f,[(k,z[k].shape) for k in z.files][:80])
    for k in z.files:
        a=z[k]
        if a.ndim==3 and a.shape[0]==289 and a.shape[1]==30: a=a[:,:,a.shape[2]//2]
        if a.ndim==3 and a.shape[1]==289 and a.shape[2]==30: a=np.median(a,0)
        if a.ndim==2 and a.shape==(289,30): out[f.replace('.npz','')+'|'+k]=a.astype(np.float32)
np.savez_compressed('/ai/aie1903/work/cl_opt/cell_dump.npz',**out); print('dumped',len(out))
