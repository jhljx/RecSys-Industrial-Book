"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
from torch import Tensor, nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch01_multitask.escm2 import ips_risk
from ch01_multitask.esmm import ESMM
from model_utils import mlp,probability_bce
from model_utils import D


def snips(error: Tensor, selected: Tensor, q: Tensor, epsilon=.02) -> Tensor:
    w=selected/q.clamp(epsilon,1-epsilon)
    # An absent factual/counterfactual group contributes differentiable zero.
    return (w*error).sum()/w.sum().clamp_min(1e-12)


class DCMT(ESMM):
    def __init__(self,d=D,normalized=True):
        super().__init__(d)
        self.counterfactual=mlp(d,1)
        self.wide_ctr=nn.Linear(d,1,bias=False)
        self.wide_factual=nn.Linear(d,1,bias=False)
        self.wide_counterfactual=nn.Linear(d,1,bias=False)
        self.normalized=normalized

    def forward(self,x):
        h=self.embedding(x)
        p=(self.ctr(h)+self.wide_ctr(x)).squeeze(-1).sigmoid()
        r=(self.cvr(h)+self.wide_factual(x)).squeeze(-1).sigmoid()
        cf=(self.counterfactual(h)+self.wide_counterfactual(x)).squeeze(-1).sigmoid()
        return {'ctr':p,'cvr':r,'cf_cvr':cf,'ctcvr':p*r}

    def loss(self,x,click,observed_conversion):
        p=self(x); q=p['ctr'].detach()
        factual=probability_bce(p['cvr'],observed_conversion)
        mirror=probability_bce(p['cf_cvr'],1-observed_conversion)
        risk=(snips(factual,click,q)+snips(mirror,1-click,1-q)) if self.normalized else (
            ips_risk(factual,click,q)+ips_risk(mirror,1-click,1-q))
        complement=(1-p['cvr']-p['cf_cvr']).abs().mean()
        return (probability_bce(p['ctr'],click).mean()+
                probability_bce(p['ctcvr'],observed_conversion).mean()+risk+.1*complement)


def main():
    from train_examples import main
    main(default_methods=['dcmt'])


if __name__ == "__main__":
    main()

