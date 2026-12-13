"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_utils import D,TASKS


class ResFlow(nn.Module):
    def __init__(self,d=D,tasks=TASKS,monotonic=False):
        super().__init__()
        self.monotonic=monotonic
        self.layers=nn.ModuleList([nn.ModuleList([nn.Linear(d,d),nn.Linear(d,d),nn.Linear(d,1)]) for _ in range(tasks)])

    def forward(self,x):
        previous=None; logits=[]
        for network in self.layers:
            h=x; current=[]
            for l,f in enumerate(network):
                native=f(h)
                if l<len(network)-1: native=torch.relu(native)
                if previous is not None:
                    if self.monotonic and l==len(network)-1: native=native.clamp_max(0)
                    h=native+previous[l]
                else: h=native
                current.append(h)
            previous=current; logits.append(h)
        return torch.cat(logits,-1)


def main():
    from train_examples import main
    main(default_methods=['resflow', 'resflow_monotonic'])


if __name__ == "__main__":
    main()

