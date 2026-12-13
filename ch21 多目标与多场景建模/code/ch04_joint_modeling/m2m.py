"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import ExpertBank,GeneratedLinear,SequenceEncoder,mix,mlp
from model_utils import D, TASKS, DOMAINS


class M2M(nn.Module):
    def __init__(self,d=D,domains=DOMAINS,tasks=TASKS):
        super().__init__(); self.tasks=tasks
        self.behavior=SequenceEncoder(d); self.performance=SequenceEncoder(d)
        self.experts=ExpertBank(3*d,d,4)
        self.scene=nn.Embedding(domains,d); self.knowledge=mlp(2*d,d)
        self.task=nn.Embedding(tasks,d)
        self.meta_attention=nn.ModuleList([GeneratedLinear(d,2*d,d) for _ in range(tasks)])
        self.score=nn.ModuleList([nn.Linear(d,1,bias=False) for _ in range(tasks)])
        self.meta_towers=nn.ModuleList([nn.ModuleList([GeneratedLinear(d,d,d) for _ in range(2)]) for _ in range(tasks)])
        self.heads=nn.ModuleList([nn.Linear(d,1) for _ in range(tasks)])

    def forward(self,x,s,behavior,performance,mask):
        b=self.behavior(behavior,mask); p=self.performance(performance,mask)
        den=mask.sum(-1,keepdim=True).clamp_min(1)
        features=torch.cat([x,b.sum(1)/den,p.sum(1)/den],-1)
        experts=self.experts(features); knowledge=self.knowledge(torch.cat([self.scene(s),x],-1))
        outputs=[]; attention=[]
        for t in range(self.tasks):
            anchor=self.task.weight[t].expand(len(x),experts.size(1),-1)
            joined=torch.cat([experts,anchor],-1)
            # GeneratedLinear accepts a per-example parameter vector. Repeat conditions
            # across experts instead of using a fixed task-scene gate.
            encoded=self.meta_attention[t](joined.flatten(0,1),knowledge[:,None].expand(-1,experts.size(1),-1).flatten(0,1))
            weights=self.score[t](encoded.tanh()).reshape(len(x),-1).softmax(-1)
            attention.append(weights); h=mix(experts,weights)
            for layer in self.meta_towers[t]: h=torch.relu(h+torch.relu(layer(h,knowledge)))
            outputs.append(F.softplus(self.heads[t](h))+1e-5)
        self.weights=attention
        return torch.cat(outputs,-1)

    @staticmethod
    def poisson_loss(rate,target):
        if (target<0).any(): raise ValueError('Poisson targets must be nonnegative')
        return (rate-target*rate.log()).mean(0).sum()


def main():
    from train_examples import main
    main(default_methods=['m2m'])


if __name__ == "__main__":
    main()

