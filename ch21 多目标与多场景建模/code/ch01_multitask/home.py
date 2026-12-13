"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import ExpertBank,mix,mlp
from model_utils import D


class FeatureGate(nn.Module):
    def __init__(self,d,branches=3):
        super().__init__()
        if d%branches:
            raise ValueError('feature width must be divisible by low-rank branch count')
        r=d//branches
        self.B=nn.Parameter(torch.randn(branches,d,r)*.1)
        self.A=nn.Parameter(torch.randn(branches,r,d)*.1)
        self.gate=nn.Linear(d,branches)

    def weights(self,x):
        fea=2*torch.sigmoid(torch.einsum('bd,ldr,lrf->blf',x,self.B,self.A))
        return (fea*self.gate(x).softmax(-1).unsqueeze(-1)).sum(1)

    def forward(self,x):
        return x*self.weights(x)


class HoMEGroup(nn.Module):
    def __init__(self,d,experts=2):
        super().__init__()
        self.features=nn.ModuleList([FeatureGate(d) for _ in range(experts)])
        self.bank=ExpertBank(d,d,experts,norm='batch')
        self.self_gate=nn.Linear(d,experts)

    def forward(self,x):
        e=torch.stack([f(g(x)) for f,g in zip(self.bank.experts,self.features)],1)
        w=self.self_gate(x)
        w=w.sigmoid() if e.size(1)==1 else w.softmax(-1)
        return e,mix(e,w)


class HoME(nn.Module):
    def __init__(self,d=D,groups=(0,1,0)):
        super().__init__()
        self.groups=tuple(groups); count=max(groups)+1
        # Slot 0 global; subsequent slots category-specific meta experts.
        self.meta=nn.ModuleList([HoMEGroup(d) for _ in range(count+1)])
        self.meta_gate=nn.ModuleList([nn.Linear(d,2*(count+1)) for _ in range(count+1)])
        self.global_experts=HoMEGroup(d)
        self.category_experts=nn.ModuleList([HoMEGroup(d) for _ in range(count)])
        self.task_experts=nn.ModuleList([HoMEGroup(d,1) for _ in groups])
        self.task_gates=nn.ModuleList([nn.Linear(2*d,5) for _ in groups])
        self.heads=nn.ModuleList([mlp(d,1) for _ in groups])

    def forward(self,x):
        if self.training and len(x)<2:
            raise ValueError('HoME expert BatchNorm needs at least two training samples')
        entries=[m(x) for m in self.meta]
        e=torch.cat([a for a,_ in entries],1); metas=[]
        for c,g in enumerate(self.meta_gate):
            # Global sees all; a category sees global and its own group only.
            allowed=torch.zeros(e.size(1),dtype=torch.bool,device=x.device)
            allowed[:2]=True
            if c==0: allowed[:]=True
            else: allowed[2*c:2*c+2]=True
            w=g(x).masked_fill(~allowed,-torch.inf).softmax(-1)
            metas.append(mix(e,w)+entries[c][1])
        global_e,_=self.global_experts(metas[0])
        categories=[m(metas[c+1])[0] for c,m in enumerate(self.category_experts)]
        out=[]
        for t,c in enumerate(self.groups):
            task_e,task_self=self.task_experts[t](metas[c+1])
            own=torch.cat([global_e,categories[c],task_e],1)
            w=self.task_gates[t](torch.cat([metas[0],metas[c+1]],-1)).softmax(-1)
            out.append(self.heads[t](mix(own,w)+task_self))
        return torch.cat(out,-1)


def main():
    from train_examples import main
    main(default_methods=['home'])


if __name__ == "__main__":
    main()

