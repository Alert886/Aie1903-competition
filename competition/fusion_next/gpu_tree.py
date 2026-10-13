"""Exact LightGBM split semantics expressed as batched GPU traversal (finite inputs only).

Leaf values already include shrinkage. No fitting, quantization or threshold
rounding is performed. Categorical split support is explicitly limited to the
registered cell-ID feature with integer values 0..216.
"""
import numpy as np
import torch


class GPUForest:
    def __init__(self,booster,device='cuda'):
        dump=booster.dump_model();assert not dump.get('average_output',False)
        trees=[];maxdepth=0
        for tree in dump['tree_info']:
            nodes=[]
            def visit(node,depth):
                nonlocal maxdepth
                maxdepth=max(maxdepth,depth);idx=len(nodes);nodes.append(None)
                if 'leaf_value' in node:nodes[idx]=(0,0.,idx,idx,float(node['leaf_value']),False,[])
                else:
                    left=visit(node['left_child'],depth+1);right=visit(node['right_child'],depth+1)
                    cat=node['decision_type']=='=='
                    assert cat or node['decision_type']=='<='
                    assert not cat or node['split_feature']==12
                    cats=[int(v) for v in str(node['threshold']).split('||')] if cat else []
                    assert all(0<=v<217 for v in cats)
                    nodes[idx]=(node['split_feature'],0. if cat else float(node['threshold']),left,right,0.,cat,cats)
                return idx
            visit(tree['tree_structure'],0);trees.append(nodes)
        nt=len(trees);width=max(map(len,trees))
        feat=np.zeros((nt,width),dtype=np.int64);threshold=np.zeros((nt,width),dtype=np.float64)
        left=np.zeros_like(feat);right=np.zeros_like(feat);values=np.zeros_like(threshold);catflag=np.zeros_like(feat,dtype=bool)
        cats=np.zeros((nt,width,217),dtype=bool)
        for t,nodes in enumerate(trees):
            for n,(f,v,l,r,out,cat,category) in enumerate(nodes):
                feat[t,n]=f;threshold[t,n]=v;left[t,n]=l;right[t,n]=r;values[t,n]=out;catflag[t,n]=cat
                cats[t,n,category]=True
        self.device=device;self.depth=maxdepth;self.ids=torch.arange(nt,device=device)[None]
        self.feat=torch.tensor(feat,device=device);self.threshold=torch.tensor(threshold,device=device)
        self.left=torch.tensor(left,device=device);self.right=torch.tensor(right,device=device)
        self.values=torch.tensor(values,device=device);self.catflag=torch.tensor(catflag,device=device);self.cats=torch.tensor(cats,device=device)

    @torch.inference_mode()
    def predict(self,x):
        assert np.isfinite(x).all()
        data=torch.as_tensor(x,device=self.device,dtype=torch.float64)
        assert bool(((data[:,12]>=0)&(data[:,12]<217)&(data[:,12]==data[:,12].round())).all())
        cell=data[:,12].long()[:,None]
        idx=torch.zeros((len(data),self.feat.shape[0]),device=self.device,dtype=torch.long)
        rows=torch.arange(len(data),device=self.device)[:,None]
        for _ in range(self.depth):
            f=self.feat[self.ids,idx]
            normal=data[rows,f]<=self.threshold[self.ids,idx]
            category=self.cats[self.ids,idx,cell]
            condition=torch.where(self.catflag[self.ids,idx],category,normal)
            idx=torch.where(condition,self.left[self.ids,idx],self.right[self.ids,idx])
        return self.values[self.ids,idx].sum(1).cpu().numpy()
