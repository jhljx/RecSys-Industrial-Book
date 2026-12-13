"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import mlp,probability_bce
from model_utils import D


class ESMM(nn.Module):
    def __init__(self,d=D):
        super().__init__()
        self.embedding=nn.Linear(d,d)  # dense stand-in for shared sparse lookup
        self.ctr=mlp(d,1); self.cvr=mlp(d,1)

    def forward(self,x):
        h=self.embedding(x)
        p=self.ctr(h).squeeze(-1).sigmoid()
        r=self.cvr(h).squeeze(-1).sigmoid()
        return {'ctr':p,'cvr':r,'ctcvr':p*r}

    def loss(self,x,click,observed_conversion):
        p=self(x)
        return (probability_bce(p['ctr'],click).mean()+
                probability_bce(p['ctcvr'],observed_conversion).mean())


def main():
    from train_examples import main
    main(default_methods=['esmm'])


if __name__ == "__main__":
    main()

