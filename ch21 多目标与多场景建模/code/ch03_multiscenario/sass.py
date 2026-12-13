"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import mlp,validate_domain
from model_utils import D,DOMAINS


class SATCell(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.reset=nn.Linear(2*d,d,bias=False); self.reset_bias=nn.Linear(d,d,bias=False)
        self.update=nn.Linear(2*d,d,bias=False); self.update_bias=nn.Linear(d,d,bias=False)
        self.candidate=nn.Linear(2*d,d,bias=False)

    def forward(self,global_h,old,a):
        cat=torch.cat([global_h,old],-1)
        r=(self.reset(cat)+self.reset_bias(a)).sigmoid()
        z=(self.update(cat)+self.update_bias(a)).sigmoid()
        candidate=self.candidate(torch.cat([r*global_h,old],-1)).tanh()
        return (1-z)*old+z*candidate


class ML_SAT(nn.Module):
    def __init__(self,d,domains,layers=2):
        super().__init__(); self.domains=domains
        self.global_layers=nn.ModuleList([nn.Linear(d,d) for _ in range(layers)])
        self.scene=nn.Embedding(domains,d); self.aux=mlp(d,d)
        self.cells=nn.ModuleList([nn.ModuleList([SATCell(d) for _ in range(layers)]) for _ in range(domains)])
        self.bias_gate=nn.Linear(2*d,d)

    def forward(self,x,s):
        validate_domain(s,self.domains,len(x)); a=self.aux(self.scene(s))
        global_h=x; local=x
        for l,f in enumerate(self.global_layers):
            global_h=torch.relu(f(global_h))
            next_local=torch.zeros_like(local)
            for domain in range(self.domains):
                rows=s==domain
                if rows.any(): next_local[rows]=self.cells[domain][l](global_h[rows],local[rows],a[rows])
            local=next_local
        gate=self.bias_gate(torch.cat([local,a],-1)).sigmoid()
        return gate*local+(1-gate)*a,global_h


def nt_xent(a,b,temperature=.2):
    if len(a)<2 or temperature<=0: raise ValueError('contrastive batch needs >=2 identities and positive temperature')
    z=F.normalize(torch.cat([a,b]),dim=-1); n=len(a)
    scores=z@z.T/temperature
    scores=scores.masked_fill(torch.eye(2*n,dtype=torch.bool,device=z.device),-torch.inf)
    positives=(torch.arange(2*n,device=z.device)+n)%(2*n)
    return F.cross_entropy(scores,positives)


def sass_pair(user,positive,negative):
    difference=F.cosine_similarity(user,negative)-F.cosine_similarity(user,positive)
    return torch.log1p(difference.sigmoid()).mean()


class SASS(nn.Module):
    def __init__(self,d=D,domains=DOMAINS):
        super().__init__()
        self.user=ML_SAT(d,domains); self.item=ML_SAT(d,domains)

    def pretrain_loss(self,user,item,s,other):
        ua,_=self.user(user,s); ub,_=self.user(user,other)
        ia,_=self.item(item,s); ib,_=self.item(item,other)
        return nt_xent(ua,ub)+nt_xent(ia,ib)

    def finetune_loss(self,user,positive,negative,s):
        u,ug=self.user(user,s); p,pg=self.item(positive,s); n,ng=self.item(negative,s)
        return sass_pair(u,p,n)+.3*sass_pair(ug,pg,ng)

    def forward(self,user,item,s):
        u,_=self.user(user,s); i,_=self.item(item,s)
        return F.cosine_similarity(u,i).unsqueeze(-1)


def main():
    from train_examples import main
    main(default_methods=['sass'])


if __name__ == "__main__":
    main()

