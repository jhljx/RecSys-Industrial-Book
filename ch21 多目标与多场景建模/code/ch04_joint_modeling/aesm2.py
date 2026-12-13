"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import ExpertBank,mix,mlp,validate_domain
from model_utils import D, TASKS, DOMAINS


def select_experts(scores: Tensor,identity: Tensor,k=1):
    """scores [B,identities,experts]; KL normalization is over identities."""
    b,c,e=scores.shape
    if k<1 or k>e: raise ValueError('expert top-k outside bank capacity')
    validate_domain(identity,c,b)
    log_distribution=scores.log_softmax(dim=1)
    own=log_distribution[torch.arange(b),identity]  # -KL(onehot || p)
    shared=log_distribution.mean(1)+math.log(c)     # -KL(uniform || p)
    specific_ids=own.topk(k,dim=-1).indices; shared_ids=shared.topk(k,dim=-1).indices
    keep=torch.zeros(b,e,dtype=torch.bool,device=scores.device)
    keep.scatter_(1,specific_ids,True); keep.scatter_(1,shared_ids,True)
    logits=scores[torch.arange(b),identity].masked_fill(~keep,-torch.inf)
    weights=logits.softmax(-1)
    auxiliary=-own.gather(1,specific_ids).mean()-shared.gather(1,shared_ids).mean()
    return weights,auxiliary,keep


class SelectionLayer(nn.Module):
    def __init__(self,d,condition,identities,experts=4,k=1):
        super().__init__(); self.identities=identities; self.k=k
        self.bank=ExpertBank(d,d,experts)
        self.gates=nn.ModuleList([nn.Linear(condition,experts) for _ in range(identities)])

    def forward(self,x,condition,identity):
        scores=torch.stack([f(condition) for f in self.gates],1)
        if self.training: scores=scores+torch.randn_like(scores)*.02*math.sqrt(scores.size(-1))
        weights,aux,self.keep=select_experts(scores,identity,self.k)
        return mix(self.bank(x),weights),aux


class AESM2(nn.Module):
    def __init__(self,d=D,domains=DOMAINS,tasks=TASKS,layers=2):
        super().__init__(); self.tasks=tasks
        self.scene=nn.Embedding(domains,d); self.task=nn.Embedding(tasks,d)
        self.scenario=SelectionLayer(d,2*d,domains)
        self.task_layers=nn.ModuleList([SelectionLayer(d,3*d,tasks) for _ in range(layers)])
        self.heads=nn.ModuleList([mlp(d,1) for _ in range(tasks)])

    def forward(self,x,s):
        condition=torch.cat([x,self.scene(s)],-1)
        scenario,aux=self.scenario(x,condition,s); result=[]
        for t in range(self.tasks):
            h=scenario; identity=torch.full_like(s,t)
            task_condition=torch.cat([condition,self.task(identity)],-1)
            for layer in self.task_layers:
                h,loss=layer(h,task_condition,identity); aux=aux+loss
            result.append(self.heads[t](h))
        self.auxiliary=.01*aux
        return torch.cat(result,-1)


def main():
    from train_examples import main
    main(default_methods=['aesm2'])


if __name__ == "__main__":
    main()

