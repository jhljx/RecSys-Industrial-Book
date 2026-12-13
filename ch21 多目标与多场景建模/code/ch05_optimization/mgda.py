"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import Tensor
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gradient_utils import check_gradients


def mgda(g: Tensor,tolerance=1e-9,iterations=2000):
    """Pairwise Frank-Wolfe with exact quadratic line search; direction/weights/gap."""
    check_gradients(g); original=g.dtype; g=g.double(); tasks=len(g)
    if tasks==1: return g[0].to(original),g.new_ones(1).to(original),0.
    if tasks==2:
        diff=g[0]-g[1]; den=diff.square().sum()
        a=(-diff@g[1]/den).clamp(0,1) if den>1e-24 else g.new_tensor(.5)
        w=torch.stack([a,1-a]); return (w@g).to(original),w.to(original),0.
    gram=g@g.T; w=g.new_full((tasks,),1/tasks)
    for _ in range(iterations):
        grad=gram@w; index=grad.argmin(); gap=w@grad-grad[index]
        if gap<=tolerance: break
        # Corrective pairwise FW transfers mass from the worst active vertex
        # to the best one. Same convex quadratic, faster at boundary optima.
        away=grad.masked_fill(w<=1e-15,-torch.inf).argmax()
        delta=torch.zeros_like(w); delta[index]+=1; delta[away]-=1
        curvature=delta@gram@delta
        step=(-(delta@grad)/curvature).clamp(min=0) if curvature>1e-24 else g.new_tensor(0.)
        step=torch.minimum(step,w[away])
        w=w+step*delta
    gap=(w@(gram@w)-(gram@w).min()).item()
    return (w@g).to(original),w.to(original),gap


def main():
    from train_examples import main
    main(default_methods=['mgda', 'mgda_ub'])


if __name__ == "__main__":
    main()

