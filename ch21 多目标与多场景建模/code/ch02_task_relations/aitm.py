"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import math
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import mlp
from model_utils import D,TASKS


class AIT(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.transfer=mlp(d,d)
        self.value=nn.Linear(d,d); self.query=nn.Linear(d,d); self.key=nn.Linear(d,d)

    def forward(self,previous,current):
        u=torch.stack([self.transfer(previous),current],1)
        # Each branch scores its OWN Q/K, not cross-branch q_prev * k_current.
        score=(self.query(u)*self.key(u)).sum(-1)/math.sqrt(u.size(-1))
        self.weights=score.softmax(-1)
        return (self.weights.unsqueeze(-1)*self.value(u)).sum(1)


class AITM(nn.Module):
    def __init__(self,d=D,tasks=TASKS):
        super().__init__()
        self.towers=nn.ModuleList([mlp(d,d) for _ in range(tasks)])
        self.transfer=nn.ModuleList([AIT(d) for _ in range(tasks-1)])
        self.heads=nn.ModuleList([nn.Linear(d,1) for _ in range(tasks)])

    def forward(self,x):
        q=[f(x) for f in self.towers]; z=[q[0]]
        for i,f in enumerate(self.transfer): z.append(f(z[-1],q[i+1]))
        return torch.cat([f(h) for f,h in zip(self.heads,z)],-1)

    @staticmethod
    def calibration(logits):
        p=logits.sigmoid()
        return (p[:,1:]-p[:,:-1]).clamp_min(0).sum(-1).mean()


def main():
    from train_examples import main
    main(default_methods=['aitm'])


if __name__ == "__main__":
    main()

