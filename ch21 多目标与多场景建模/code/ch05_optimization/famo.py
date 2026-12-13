"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))



class FAMO(nn.Module):
    def __init__(self,tasks=3,lr=.1,decay=.01,epsilon=1e-8):
        super().__init__(); self.lr,self.decay,self.epsilon=lr,decay,epsilon
        self.register_buffer('xi',torch.zeros(tasks))

    def positive(self,losses):
        if (losses<0).any(): raise ValueError('FAMO needs nonnegative losses or declared lower-bound shift')
        return losses+self.epsilon

    def weights(self,losses):
        loss=self.positive(losses.detach()); ratio=self.xi.softmax(-1)/loss
        return ratio/ratio.sum()

    @torch.no_grad()
    def update(self,before,after):
        delta=self.positive(before).log()-self.positive(after).log()
        z=self.xi.softmax(-1)
        # J_softmax^T Delta = z * (Delta - <z,Delta>).
        direction=z*(delta-(z*delta).sum())
        self.xi.sub_(self.lr*(direction+self.decay*self.xi))
        return direction


def main():
    from train_examples import main
    main(default_methods=['famo'])


if __name__ == "__main__":
    main()

