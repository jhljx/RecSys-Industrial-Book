"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import ExpertBank,mix,mlp,validate_domain
from model_utils import D,DOMAINS


class HMoE(nn.Module):
    def __init__(self,d=D,domains=DOMAINS):
        super().__init__(); self.domains=domains
        self.experts=ExpertBank(d,d,4); self.expert_gate=nn.Linear(d,4)
        self.towers=nn.ModuleList([mlp(d,1) for _ in range(domains)])
        self.scene_gate=nn.Linear(d,domains)

    def forward(self,x,s):
        validate_domain(s,self.domains,len(x))
        h=mix(self.experts(x),self.expert_gate(x).softmax(-1))
        probabilities=torch.cat([f(h).sigmoid() for f in self.towers],-1)
        source=torch.where(F.one_hot(s,self.domains).bool(),probabilities,probabilities.detach())
        self.weights=self.scene_gate(x).softmax(-1)
        p=(source*self.weights).sum(-1)
        return torch.logit(p.clamp(1e-7,1-1e-7)).unsqueeze(-1)


def main():
    from train_examples import main
    main(default_methods=['hmoe'])


if __name__ == "__main__":
    main()

