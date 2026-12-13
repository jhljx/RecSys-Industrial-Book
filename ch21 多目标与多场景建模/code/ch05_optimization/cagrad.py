"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import Tensor
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gradient_utils import check_gradients,simplex_projection


def cagrad(g: Tensor,c=.4,iterations=1500,tolerance=1e-8):
    """Convex dual in task space; no rescale outside the chapter's trust ball.

    Tiny norm smoothing makes the dual differentiable; report a primal/dual gap
    so a finite iteration result is not mistaken for an exact optimizer.
    """
    check_gradients(g)
    if not 0<=c<1: raise ValueError('CAGrad c must satisfy 0 <= c < 1')
    original=g.dtype; g=g.double(); mean=g.mean(0); radius=c*mean.norm()
    w=g.new_full((len(g),),1/len(g))
    if c==0 or radius<1e-15: return mean.to(original),w.to(original),0.
    gram=g@g.T; linear=g@mean; smoothing=1e-12
    def objective(weight):
        return weight@linear+radius*torch.sqrt((weight@gram@weight).clamp_min(0)+smoothing**2)
    step=1.
    for _ in range(iterations):
        norm=torch.sqrt((w@gram@w).clamp_min(0)+smoothing**2)
        grad=linear+radius*(gram@w)/norm
        old=objective(w)
        for _ in range(40):
            candidate=simplex_projection(w-step*grad); delta=candidate-w
            if objective(candidate)<=old+grad@delta+delta.square().sum()/(2*step)+1e-14: break
            step*=.5
        w=candidate; step=min(step*1.2,10.)
        if delta.norm()<tolerance: break
    weighted=w@g; norm=weighted.norm()
    direction=mean+radius*weighted/torch.sqrt(norm.square()+smoothing**2)
    dual=objective(w); primal=(g@direction).min()
    gap=max((dual-primal).item(),0.)
    return direction.to(original),w.to(original),gap


def main():
    from train_examples import main
    main(default_methods=['cagrad'])


if __name__ == "__main__":
    main()

