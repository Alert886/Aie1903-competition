"""Add a learned past-24h convolutional encoder to the causal expert study."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import grid273_hazard_peak_gpu as study
from experiment import sha

original_features=study.build_features

def context_features(values,parent,origin):
    base,anchor=original_features(values,parent,origin)
    observed=np.ascontiguousarray(values[:origin][-288:],dtype=float)
    assert observed.shape==(288,273)
    own=np.log1p(observed).reshape(72,4,273).mean(1).T
    sums=np.zeros((288,int(parent.max())+1))
    for group in np.unique(parent):
        sums[:,group]=observed[:,parent==group].sum(1)
    regional=np.log1p(sums[:,parent]).reshape(72,4,273).mean(1).T
    past=np.concatenate([own,regional],-1)
    x=np.concatenate([base,np.broadcast_to(past,(289,273,144))],-1).astype('f4')
    assert np.isfinite(x).all()
    return x,anchor

class ContextExpert(nn.Module):
    def __init__(self,width,parents,embedded):
        super().__init__()
        self.embedded=embedded
        self.history=nn.Sequential(nn.Conv1d(2,16,5,padding=2),nn.SiLU(),
            nn.Conv1d(16,16,5,stride=3,padding=2),nn.SiLU(),nn.Flatten(),
            nn.Linear(16*24,24),nn.SiLU())
        if embedded:
            self.grid=nn.Embedding(273,8); self.parent=nn.Embedding(parents,4)
            nn.init.normal_(self.grid.weight,std=.03); nn.init.normal_(self.parent.weight,std=.03)
        self.encoder=nn.Sequential(nn.Linear(width-144+24+(12 if embedded else 0),96),
            nn.SiLU(),nn.Dropout(.10),nn.Linear(96,96),nn.SiLU())
        self.classifier=nn.Linear(96,9); self.regressor=nn.Linear(96,6)
        nn.init.zeros_(self.regressor.weight); nn.init.zeros_(self.regressor.bias)
    def forward(self,x,grid,parent):
        history=self.history(x[:,-144:].reshape(-1,2,72))
        fields=[x[:,:-144],history]
        if self.embedded:
            fields.extend([self.grid(grid),self.parent(parent)])
        h=self.encoder(torch.cat(fields,-1))
        return self.classifier(h),self.regressor(h).tanh()

if __name__=='__main__':
    print(json.dumps(dict(model='past24h_context_cnn',source_sha256=sha(Path(__file__)),
        training_dependency_sha256=sha(Path(study.__file__)))),flush=True)
    study.Expert=ContextExpert
    study.build_features=context_features
    study.__file__=__file__
    study.main()
