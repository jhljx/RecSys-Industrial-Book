"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import ExpertBank,mlp
from model_utils import D,TASKS


class HardConcrete(nn.Module):
    def __init__(self, shape, beta=2/3, gamma=-.1, zeta=1.1):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(shape))
        self.beta, self.gamma, self.zeta = beta, gamma, zeta

    def forward(self) -> Tensor:
        if self.training:
            u = torch.rand_like(self.log_alpha).clamp(1e-6,1-1e-6)
            s = ((u.log() - torch.log1p(-u) + self.log_alpha)/self.beta).sigmoid()
        else:
            s = self.log_alpha.sigmoid()
        return (s*(self.zeta-self.gamma)+self.gamma).clamp(0,1)

    def expected_l0(self) -> Tensor:
        # P(z > 0), not P(z exactly 1) after continuous relaxation.
        return (self.log_alpha-self.beta*math.log(-self.gamma/self.zeta)).sigmoid().sum()


class SNR(nn.Module):
    def __init__(self, d=D, tasks=TASKS, mode='trans', blocks=3):
        super().__init__()
        if mode not in {'trans','aver'}:
            raise ValueError('SNR mode must be trans or aver')
        self.mode, self.tasks = mode,tasks
        self.bottom = ExpertBank(d,d,blocks)
        self.route = HardConcrete((tasks,blocks))
        self.transforms = nn.ModuleList([nn.ModuleList([nn.Linear(d,d,bias=False)
            for _ in range(blocks)]) for _ in range(tasks)]) if mode=='trans' else None
        self.towers = nn.ModuleList([mlp(d,1) for _ in range(tasks)])

    def forward(self,x):
        low,z = self.bottom(x),self.route()
        out=[]
        for t in range(self.tasks):
            e = low if self.transforms is None else torch.stack([
                f(low[:,j]) for j,f in enumerate(self.transforms[t])],1)
            # SNR-Aver is an unnormalized weighted SUM.
            h=(e*z[t,None,:,None]).sum(1)
            out.append(self.towers[t](h))
        return torch.cat(out,-1)

    def regularization(self):
        return .002*self.route.expected_l0()


def main():
    from train_examples import main
    main(default_methods=['snr_trans', 'snr_aver'])


if __name__ == "__main__":
    main()

