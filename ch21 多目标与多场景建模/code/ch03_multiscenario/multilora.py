"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import math
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import DomainNorm,LowRank,validate_domain
from model_utils import D,DOMAINS


class MultiLoRA(nn.Module):
    def __init__(self,d=D,domains=DOMAINS,aux_domains=2,rank=3):
        super().__init__(); self.domains,self.aux_domains=domains,aux_domains
        self.base=nn.ModuleList([nn.Linear(d,d),nn.Linear(d,d)])
        self.head=nn.Linear(d,1)
        self.natural=nn.ModuleList([LowRank(d,d,domains,rank,scaled=True) for _ in self.base])
        self.auxiliary=nn.ModuleList([LowRank(d,d,aux_domains,rank,scaled=True) for _ in self.base])
        self.query=nn.ModuleList([nn.Linear(d,rank,bias=False) for _ in self.base])
        self.key=nn.ModuleList([nn.Linear(d,rank,bias=False) for _ in self.base])
        self.norm_n=nn.ModuleList([DomainNorm(d,domains) for _ in self.base])
        self.norm_a=nn.ModuleList([DomainNorm(d,aux_domains) for _ in self.base])
        self.norm_joint=nn.ModuleList([DomainNorm(d,domains*aux_domains) for _ in self.base])
        self.rank=rank; self.stage='pretrain'; self.direction='natural'
        self.set_stage('pretrain')

    def set_stage(self,stage,direction='natural'):
        if stage not in {'pretrain','adapt','fusion'} or direction not in {'natural','auxiliary'}:
            raise ValueError('invalid MultiLoRA training stage/direction')
        self.stage,self.direction=stage,direction
        for p in self.parameters(): p.requires_grad_(False)
        active=[self.base,self.head] if stage=='pretrain' else (
            [self.natural,self.norm_n] if stage=='adapt' and direction=='natural' else
            [self.auxiliary,self.norm_a] if stage=='adapt' else [self.query,self.key,self.norm_joint])
        for module in active:
            for p in module.parameters(): p.requires_grad_(True)

    def forward(self,x,s,aux):
        validate_domain(s,self.domains,len(x)); validate_domain(aux,self.aux_domains,len(x))
        h=x; weights=[]
        for i,base in enumerate(self.base):
            shared=base(h)
            if self.stage=='pretrain': out=shared
            elif self.stage=='adapt':
                delta=self.natural[i](h,s) if self.direction=='natural' else self.auxiliary[i](h,aux)
                norm=self.norm_n[i] if self.direction=='natural' else self.norm_a[i]
                out=norm(shared+delta,s if self.direction=='natural' else aux)
            else:
                values=torch.stack([self.natural[i](h,s),self.auxiliary[i](h,aux)],1)
                q=self.query[i](shared); k=self.key[i](values)
                w=(q[:,None]*k).sum(-1).div(math.sqrt(self.rank)).softmax(-1)
                weights.append(w)
                out=self.norm_joint[i](shared+(values*w.unsqueeze(-1)).sum(1),s*self.aux_domains+aux)
            h=torch.relu(out)
        self.weights=weights
        return self.head(h)


def main():
    from train_examples import main
    main(default_methods=['multilora'])


if __name__ == "__main__":
    main()

