"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import DomainNorm,StarLinear,mlp
from model_utils import D,DOMAINS


class STAR(nn.Module):
    def __init__(self,d=D,domains=DOMAINS):
        super().__init__(); self.domains=domains
        self.pn=DomainNorm(d,domains,partitioned=True)
        self.layers=nn.ModuleList([StarLinear(d,d,domains),StarLinear(d,1,domains)])
        self.scene=nn.Embedding(domains,4); self.aux=mlp(d+4,1)

    def forward(self,x,s):
        h=self.pn(x,s)
        h=torch.relu(self.layers[0](h,s))
        return self.layers[1](h,s)+self.aux(torch.cat([x,self.scene(s)],-1))


def main():
    from train_examples import main
    main(default_methods=['star'])


if __name__ == "__main__":
    main()

