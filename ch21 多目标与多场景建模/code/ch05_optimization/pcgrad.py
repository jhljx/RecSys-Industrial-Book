"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import Tensor
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gradient_utils import check_gradients


def pcgrad(g: Tensor,seed=21):
    check_gradients(g); corrected=g.clone(); generator=torch.Generator().manual_seed(seed)
    for i in range(len(g)):
        for j in torch.randperm(len(g),generator=generator).tolist():
            if i==j: continue
            den=g[j].square().sum(); dot=corrected[i]@g[j]
            if dot<0 and den>0: corrected[i]=corrected[i]-dot/den*g[j]
    return corrected.mean(0),corrected


def main():
    from train_examples import main
    main(default_methods=['pcgrad'])


if __name__ == "__main__":
    main()

