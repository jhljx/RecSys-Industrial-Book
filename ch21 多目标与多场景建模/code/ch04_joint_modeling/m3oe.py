"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import ExpertBank,StarLinear,mix,mlp,validate_domain
from model_utils import D, TASKS, DOMAINS


def own_other(experts,index,beta):
    """Same formula for domains and tasks, with explicit singleton reduction."""
    own=experts[torch.arange(len(experts)),index]
    if experts.size(1)==1: return own
    other=(experts.sum(1)-own)/(experts.size(1)-1)
    return beta[:,None]*own+(1-beta[:,None])*other


class M3oE(nn.Module):
    def __init__(self,d=D,domains=DOMAINS,tasks=TASKS):
        super().__init__(); self.domains,self.tasks=domains,tasks
        self.domain_transform=StarLinear(d,d,domains); self.common_project=nn.Linear(d,d)
        self.domain_agnostic=mlp(d,d)
        self.shared=ExpertBank(d,d,4,norm='layer')
        self.domain=ExpertBank(d,d,domains,norm='layer'); self.task=ExpertBank(d,d,tasks,norm='layer')
        self.gates=nn.ModuleList([nn.ModuleList([nn.Linear(d,4) for _ in range(tasks)]) for _ in range(domains)])
        self.heads=nn.ModuleList([nn.ModuleList([mlp(d,1) for _ in range(tasks)]) for _ in range(domains)])
        self.alpha_domain=nn.Parameter(torch.zeros(domains)); self.beta_domain=nn.Parameter(torch.zeros(domains))
        self.alpha_task=nn.Parameter(torch.zeros(tasks)); self.beta_task=nn.Parameter(torch.zeros(tasks))

    def fusion_parameters(self): return [self.alpha_domain,self.beta_domain,self.alpha_task,self.beta_task]

    def forward(self,x,s):
        validate_domain(s,self.domains,len(x))
        h=self.common_project(self.domain_transform(x,s))+self.domain_agnostic(x)
        shared=self.shared(h); domains=self.domain(h); tasks=self.task(h)
        domain_h=own_other(domains,s,self.beta_domain[s].sigmoid())
        out=x.new_zeros(len(x),self.tasks)
        for domain in range(self.domains):
            rows=s==domain
            if not rows.any(): continue
            for t in range(self.tasks):
                task_idx=torch.full_like(s,t)
                task_h=own_other(tasks,task_idx,self.beta_task[t].sigmoid().expand(len(x)))
                sh=mix(shared[rows],self.gates[domain][t](h[rows]).softmax(-1))
                combined=sh+self.alpha_domain[domain].sigmoid()*domain_h[rows]+self.alpha_task[t].sigmoid()*task_h[rows]
                out[rows,t]=self.heads[domain][t](combined).squeeze(-1)
        return out


def main():
    from train_examples import main
    main(default_methods=['m3oe'])


if __name__ == "__main__":
    main()

