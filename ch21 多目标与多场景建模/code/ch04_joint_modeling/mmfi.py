"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import mlp
from model_utils import D, TASKS, DOMAINS


class InteractionAttention(nn.Module):
    """Full -> shared/private experts -> specific sparse interaction weights."""
    def __init__(self,width,positions,d,domains,tasks):
        super().__init__(); self.domains,self.tasks=domains,tasks
        self.full=nn.Linear(width,d)
        self.shared=nn.ModuleList([nn.Linear(d,d) for _ in range(2)])
        self.private=nn.ModuleList([nn.Linear(d,d) for _ in range(domains*tasks)])
        self.gates=nn.ModuleList([nn.Linear(positions*width+d,3) for _ in range(domains*tasks)])
        self.specific=nn.ModuleList([nn.Linear(d,1) for _ in range(domains*tasks)])

    def forward(self,features,st,s,t,hard=False,temperature=.4):
        full=torch.relu(self.full(features)); outputs=features.new_zeros(features.shape[:2])
        shared=[f(full) for f in self.shared]
        for domain in range(self.domains):
            rows=s==domain
            if not rows.any(): continue
            i=domain*self.tasks+t
            experts=torch.stack([h[rows] for h in shared]+[self.private[i](full[rows])],1)
            weights=self.gates[i](torch.cat([features[rows].flatten(1),st[rows]],-1)).softmax(-1)
            partial=(experts*weights[:,:,None,None]).sum(1)
            scores=self.specific[i](partial).squeeze(-1)
            outputs[rows]=scores.tanh().relu() if hard else (scores/temperature).softmax(-1)
        return outputs


class MMFI(nn.Module):
    def __init__(self,d=D,domains=DOMAINS,tasks=TASKS,fields=3,hard=False):
        super().__init__()
        if d%fields or fields<2: raise ValueError('MMFI needs >=2 equal-width fields')
        self.fields,self.width,self.tasks,self.hard=fields,d//fields,tasks,hard
        pairs=torch.triu_indices(fields,fields,1)
        self.register_buffer('pairs',pairs)
        self.field_weight=nn.Parameter(torch.ones(pairs.size(1)))
        self.scene=nn.Embedding(domains,d); self.task=nn.Embedding(tasks,d)
        self.st_weight=nn.Parameter(torch.ones(domains,tasks)); self.first_weight=nn.Parameter(torch.randn(fields,self.width)*.1)
        self.second_attention=InteractionAttention(self.width,len(self.field_weight),d,domains,tasks)
        self.first_attention=InteractionAttention(1,fields,d,domains,tasks)
        self.bias=nn.Parameter(torch.zeros(domains,tasks))
        self.heads=nn.ModuleList([mlp(fields+len(self.field_weight)*self.width,1) for _ in range(tasks)])

    def forward(self,x,s):
        fields=x.reshape(-1,self.fields,self.width)
        pairs=fields[:,self.pairs[0]]*fields[:,self.pairs[1]]*self.field_weight[None,:,None]
        first=(fields*self.first_weight).sum(-1,keepdim=True); out=[]; weights=[]
        for t in range(self.tasks):
            st=self.scene(s)*self.task.weight[t]*self.st_weight[s,t,None]
            a=self.second_attention(pairs,st,s,t,self.hard)
            b=self.first_attention(first,st,s,t,self.hard)
            weights.append(a)
            feature=torch.cat([(first*b[:,:,None]+self.bias[s,t,None,None]).flatten(1),(pairs*a[:,:,None]).flatten(1)],-1)
            out.append(self.heads[t](feature))
        self.weights=weights
        return torch.cat(out,-1)


def main():
    from train_examples import main
    main(default_methods=['mmfi', 'mmfi_hard'])


if __name__ == "__main__":
    main()

