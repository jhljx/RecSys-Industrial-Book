"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))



class Uncertainty(nn.Module):
    def __init__(self,kinds=('classification','classification','regression')):
        super().__init__()
        if any(k not in {'classification','regression'} for k in kinds): raise ValueError('invalid task likelihood')
        self.log_variance=nn.Parameter(torch.zeros(len(kinds)))
        self.register_buffer('coefficient',torch.tensor([.5 if k=='regression' else 1. for k in kinds]))

    def weights(self): return self.coefficient*torch.exp(-self.log_variance)

    def forward(self,losses): return (self.weights()*losses+.5*self.log_variance).sum()


def main():
    from train_examples import main
    main(default_methods=['uncertainty'])


if __name__ == "__main__":
    main()

