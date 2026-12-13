"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import ExpertBank,mix,mlp,validate_domain
from model_utils import D, TASKS, DOMAINS


class SEI(nn.Module):
    def __init__(self,a,d):
        super().__init__(); self.bank=ExpertBank(a,d,2); self.gate=nn.Linear(a,2)

    def forward(self,x): return mix(self.bank(x),self.gate(x).softmax(-1))


class CGC(nn.Module):
    def __init__(self,a,d,tasks):
        super().__init__(); self.shared=ExpertBank(a,d,2)
        self.private=nn.ModuleList([ExpertBank(a,d,2) for _ in range(tasks)])
        self.gates=nn.ModuleList([nn.Linear(a,4) for _ in range(tasks)])
        self.heads=nn.ModuleList([mlp(d,1) for _ in range(tasks)])

    def forward(self,x):
        shared=self.shared(x)
        return torch.cat([head(mix(torch.cat([shared,private(x)],1),gate(x).softmax(-1)))
            for private,gate,head in zip(self.private,self.gates,self.heads)],-1)


class HiNet(nn.Module):
    def __init__(self,d=D,domains=DOMAINS,tasks=TASKS):
        super().__init__(); self.domains,self.tasks=domains,tasks
        self.shared=SEI(d,d); self.private=nn.ModuleList([SEI(d,d) for _ in range(domains)])
        self.scene=nn.Embedding(domains,d)
        self.san=nn.ModuleList([nn.Linear(d,max(domains-1,1)) for _ in range(domains)])
        self.cgc=nn.ModuleList([CGC(3*d,d,tasks) for _ in range(domains)])

    def forward(self,x,s):
        validate_domain(s,self.domains,len(x)); common=self.shared(x)
        private=[f(x) for f in self.private]; out=x.new_zeros(len(x),self.tasks)
        for domain in range(self.domains):
            rows=s==domain
            if not rows.any(): continue
            others=[h[rows] for j,h in enumerate(private) if j!=domain]
            if others:
                e=torch.stack(others,1)
                w=self.san[domain](self.scene(s[rows])).softmax(-1); cross=mix(e,w)
            else: cross=torch.zeros_like(common[rows])
            condition=torch.cat([common[rows],private[domain][rows],cross],-1)
            out[rows]=self.cgc[domain](condition)
        return out

    @staticmethod
    def scene_loss(logits,y,s,proportions,mask=None):
        if (proportions<=0).any(): raise ValueError('scene sampling proportions must be positive')
        mask=torch.ones_like(y,dtype=torch.bool) if mask is None else mask.bool()
        target=torch.where(mask,y,torch.zeros_like(y))
        per=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*mask).sum(-1)
        # Inverse-proportion weighting operates on exposure samples; absent labels
        # contribute zero without inventing another scene's supervision.
        return (per/proportions[s]).mean()


def main():
    from train_examples import main
    main(default_methods=['hinet'])


if __name__ == "__main__":
    main()

