"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import ExpertBank,mix,mlp
from model_utils import D,TASKS


class FusionLayer(nn.Module):
    def __init__(self,d,units,experts,output_units=None):
        super().__init__()
        output_units=units if output_units is None else output_units
        self.banks = nn.ModuleList([ExpertBank(d,d,experts) for _ in range(units)])
        self.gates = nn.ModuleList([nn.Linear(d,units*experts) for _ in range(output_units)])
        self.native = nn.Parameter(torch.ones(output_units,experts)/experts)

    def forward(self,h):
        native=[bank(h[:,t]) for t,bank in enumerate(self.banks)]
        all_e=torch.cat(native,1)
        return torch.stack([mix(all_e,gate(h[:,t]).softmax(-1)) +
            (native[t]*self.native[t,None,:,None]).sum(1)
            for t,gate in enumerate(self.gates)],1)


class AdaTT(nn.Module):
    def __init__(self,d=D,tasks=TASKS,layers=2,experts=2,shared=True):
        super().__init__()
        self.tasks,self.units=tasks,tasks+int(shared)
        self.layers=nn.ModuleList([FusionLayer(d,self.units,experts,
            tasks if i==layers-1 else self.units) for i in range(layers)])
        self.heads=nn.ModuleList([mlp(d,1) for _ in range(tasks)])

    def forward(self,x):
        h=x[:,None].expand(-1,self.units,-1)
        for layer in self.layers:
            h=layer(h)
        # Final shared unit's fused output is not used: only its experts are consumed.
        return torch.cat([head(h[:,t]) for t,head in enumerate(self.heads)],-1)


def main():
    from train_examples import main
    main(default_methods=['adatt_sp', 'adatt'])


if __name__ == "__main__":
    main()

