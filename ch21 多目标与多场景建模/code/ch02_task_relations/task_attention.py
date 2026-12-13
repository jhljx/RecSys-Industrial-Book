"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import MMoE
from model_utils import D,TASKS


class TaskAttention(nn.Module):
    def __init__(self,d=D,tasks=TASKS,heads=3,zero_residual=True):
        super().__init__()
        if d%heads: raise ValueError('attention width must divide into heads')
        self.base=MMoE(d,d,tasks)
        self.attention=nn.MultiheadAttention(d,heads,dropout=0,batch_first=True)
        self.residual=nn.ModuleList([nn.Linear(d,1) for _ in range(tasks)])
        if zero_residual:
            for f in self.residual: nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)

    def forward(self,x,return_base=False):
        tokens=self.base.tokens(x); base=self.base.predict(tokens)
        context,self.weights=self.attention(tokens,tokens,tokens,average_attn_weights=False)
        delta=torch.cat([f(context[:,t]) for t,f in enumerate(self.residual)],-1)
        out=base+delta
        return (out,base,delta) if return_base else out


def main():
    from train_examples import main
    main(default_methods=['task_attention'])


if __name__ == "__main__":
    main()

