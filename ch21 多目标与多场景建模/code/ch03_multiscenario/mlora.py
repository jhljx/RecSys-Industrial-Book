"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import LowRank,validate_domain
from model_utils import D,DOMAINS


class MLoRA(nn.Module):
    def __init__(self,d=D,domains=DOMAINS,temperature=4):
        super().__init__(); self.domains=domains; self.adapt=False
        self.base=nn.ModuleList([nn.Linear(d,d),nn.Linear(d,1)])
        self.adapters=nn.ModuleList([LowRank(d,d,domains,max(d//temperature,1)),LowRank(d,1,domains,1)])

    def set_stage(self,stage):
        if stage not in {'pretrain','adapt'}: raise ValueError('unknown MLoRA stage')
        self.adapt=stage=='adapt'
        for p in self.base.parameters(): p.requires_grad_(not self.adapt)
        for p in self.adapters.parameters(): p.requires_grad_(self.adapt)

    def forward(self,x,s):
        validate_domain(s,self.domains,len(x)); h=x
        for i,(base,adapter) in enumerate(zip(self.base,self.adapters)):
            h=base(h)+(adapter(h,s) if self.adapt else 0)
            if i==0: h=torch.relu(h)
        return h


def main():
    from train_examples import main
    main(default_methods=['mlora'])


if __name__ == "__main__":
    main()

