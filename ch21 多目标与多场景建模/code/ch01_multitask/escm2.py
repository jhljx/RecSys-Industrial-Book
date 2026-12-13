"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
from torch import Tensor
from torch.nn import functional as F
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch01_multitask.esmm import ESMM
from model_utils import mlp,probability_bce
from model_utils import D


def ips_risk(error: Tensor, click: Tensor, q: Tensor, epsilon=.02) -> Tensor:
    return (click*error/q.clamp(epsilon,1-epsilon)).mean()


def dr_risk(error: Tensor, imputed: Tensor, click: Tensor, q: Tensor, epsilon=.02):
    w=click/q.clamp(epsilon,1-epsilon)
    residual=error-imputed
    return (imputed+w*residual).mean(), (w*residual.square()).mean()


class ESCM2(ESMM):
    def __init__(self,d=D,variant='ips',detach_propensity=True):
        super().__init__(d)
        if variant not in {'ips','dr'}: raise ValueError('variant must be ips or dr')
        self.variant,self.detach_propensity=variant,detach_propensity
        self.imputer=mlp(d,1) if variant=='dr' else None

    def loss(self,x,click,observed_conversion):
        p=self(x)
        # Nonclick values are storage zeros, never interpreted as observed CVR labels.
        error=probability_bce(p['cvr'],observed_conversion)
        q=p['ctr'].detach() if self.detach_propensity else p['ctr']
        risk=ips_risk(error,click,q)
        if self.imputer is not None:
            imputed=F.softplus(self.imputer(self.embedding(x))).squeeze(-1)
            # Separate predictor and imputer updates: a free error imputer must not
            # reduce its own target by moving the CVR network.
            risk,_=dr_risk(error,imputed.detach(),click,q)
            _,imp=dr_risk(error.detach(),imputed,click,q)
            risk=risk+imp
        base=probability_bce(p['ctr'],click).mean()+probability_bce(p['ctcvr'],observed_conversion).mean()
        return base + risk


def main():
    from train_examples import main
    main(default_methods=['escm2_ips', 'escm2_dr'])


if __name__ == "__main__":
    main()

