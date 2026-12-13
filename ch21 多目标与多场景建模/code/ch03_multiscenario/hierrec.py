"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import GeneratedLinear,mlp,validate_domain
from model_utils import D,DOMAINS


class HierRec(nn.Module):
    def __init__(self,d=D,domains=DOMAINS,fields=3,heads=2):
        super().__init__()
        if d%fields: raise ValueError('dense feature width must divide into fields')
        self.fields,self.heads,self.d=fields,heads,d
        self.scene=nn.Embedding(domains,d)
        self.global_net=mlp(d,d)
        self.explicit=GeneratedLinear(d,d,d)
        self.field_weights=nn.Linear(d,heads*fields)
        self.implicit_condition=mlp(d,d)
        self.implicit=GeneratedLinear(d,d,d)
        self.head=mlp(heads*d,1)

    def forward(self,x,s):
        validate_domain(s,len(self.scene.weight),len(x))
        c=self.scene(s); explicit=self.explicit(self.global_net(x),c)
        self.weights=self.field_weights(c).reshape(-1,self.heads,self.fields).softmax(-1)
        fields=x.reshape(-1,self.fields,self.d//self.fields)
        # Preserve weighted concatenation, rather than summing fields away.
        weighted=(fields[:,None]*self.weights.unsqueeze(-1)).flatten(2)
        outputs=[self.implicit(explicit,self.implicit_condition(weighted[:,i])) for i in range(self.heads)]
        return self.head(torch.cat(outputs,-1))


def main():
    from train_examples import main
    main(default_methods=['hierrec'])


if __name__ == "__main__":
    main()

