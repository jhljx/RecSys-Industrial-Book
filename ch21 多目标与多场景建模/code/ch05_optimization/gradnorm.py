"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gradient_utils import task_gradient_matrix


class GradNorm(nn.Module):
    def __init__(self,tasks=3,alpha=1.5):
        super().__init__(); self.alpha=alpha
        self.weights=nn.Parameter(torch.ones(tasks)); self.register_buffer('initial',torch.empty(0))

    def auxiliary(self,losses,shared):
        if not len(self.initial): self.initial=losses.detach().clone().clamp_min(1e-12)
        norms=task_gradient_matrix(losses,list(shared)).norm(dim=1)
        # Only the weights carry gradients: no second-order update of model parameters.
        actual=self.weights*norms
        relative=losses.detach()/self.initial; inverse=relative/relative.mean().clamp_min(1e-12)
        target=(actual.mean()*inverse.pow(self.alpha)).detach()
        return (actual-target).abs().sum(),actual.detach(),target

    @torch.no_grad()
    def normalize(self):
        self.weights.clamp_(min=1e-6)
        self.weights.mul_(len(self.weights)/self.weights.sum())


def main():
    from train_examples import main
    main(default_methods=['gradnorm'])


if __name__ == "__main__":
    main()

