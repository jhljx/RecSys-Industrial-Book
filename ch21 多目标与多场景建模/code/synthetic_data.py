"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor


D, TASKS, DOMAINS = 12, 3, 3


@dataclass
class Batch:
    x: Tensor
    s: Tensor
    aux: Tensor
    y: Tensor
    label_mask: Tensor
    ids: Tensor
    history: Tensor
    history_mask: Tensor
    target: Tensor
    click: Tensor
    conversion: Tensor
    propensity: Tensor
    potential: Tensor  # ORACLE, evaluation only: never feed nonclick labels to CVR
    counts: Tensor


def synthetic(n=72, seed=21) -> Batch:
    """[MOCK] Known selection mechanism, mixed domains and nested task labels."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, D, generator=g)
    s = torch.arange(n).remainder(DOMAINS)
    x[:, 1] += (s.float()-1)*.7
    aux = (x[:, 2] > 0).long()
    propensity = (.3*x[:,0] + .4*x[:,1] -.3).sigmoid().clamp(.08,.92)
    cv = (x[:,0] - .6*x[:,2] + .2*s.float() -.4).sigmoid()
    click = torch.bernoulli(propensity, generator=g)
    potential = torch.bernoulli(cv, generator=g)
    conversion = click * potential
    y = torch.stack([click, conversion, conversion * (x[:,3] > -.2)], -1)
    lm = torch.rand(n,TASKS,generator=g) > .1
    ids = torch.randint(0,64,(n,3),generator=g)
    hist = torch.randn(n,3,6,D,generator=g)*.3
    target = x.clone()
    hist[:,:,0] += target[:,None,:]*.4
    hm = torch.rand(n,3,6,generator=g) > .15
    hm[0] = False
    counts = torch.poisson((x[:,:TASKS]*.3+1).exp(), generator=g)
    return Batch(x,s,aux,y,lm,ids,hist,hm,target,click,conversion,propensity,potential,counts)
