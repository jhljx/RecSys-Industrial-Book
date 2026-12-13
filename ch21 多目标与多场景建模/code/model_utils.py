"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F


D, TASKS, DOMAINS = 12, 3, 3


def mlp(a: int, b: int, hidden: int = 24) -> nn.Sequential:
    return nn.Sequential(nn.Linear(a, hidden), nn.SiLU(), nn.Linear(hidden, b))


def validate_domain(s: Tensor, n: int, batch: int) -> None:
    if s.dtype != torch.long or s.shape != (batch,) or ((s < 0) | (s >= n)).any():
        raise ValueError(f'domain must be int64 [batch], in [0,{n})')


def safe_softmax(scores: Tensor, mask: Tensor, dim: int = -1) -> Tensor:
    """All-missing rows return zero, with no NaN or fictitious uniform interest."""
    mask = torch.broadcast_to(mask.bool(), scores.shape)
    logits = scores.masked_fill(~mask, -torch.inf)
    logits = torch.where(mask.any(dim, keepdim=True), logits, torch.zeros_like(logits))
    return logits.softmax(dim) * mask


def masked_bce(logits: Tensor, y: Tensor, mask: Tensor | None = None) -> Tensor:
    mask = torch.ones_like(y, dtype=torch.bool) if mask is None else mask.bool()
    # A missing label may be NaN: replace BEFORE computing BCE.
    target = torch.where(mask, y, torch.zeros_like(y))
    per = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    return (per * mask).sum(0) / mask.sum(0).clamp_min(1)


class ExpertBank(nn.Module):
    def __init__(self, a: int, d: int, count: int, norm: str = ''):
        super().__init__()
        def expert():
            if norm == 'batch':
                return nn.Sequential(nn.Linear(a, d), nn.BatchNorm1d(d), nn.SiLU())
            if norm == 'layer':
                return nn.Sequential(nn.Linear(a, d), nn.LayerNorm(d), nn.ReLU())
            return mlp(a, d)
        self.experts = nn.ModuleList([expert() for _ in range(count)])

    def forward(self, x: Tensor) -> Tensor:
        return torch.stack([e(x) for e in self.experts], 1)


def mix(experts: Tensor, weights: Tensor) -> Tensor:
    return torch.einsum('be,bed->bd', weights, experts)


class MMoE(nn.Module):
    def __init__(self, a=D, d=D, tasks=TASKS, experts=4):
        super().__init__()
        self.bank = ExpertBank(a, d, experts)
        self.gates = nn.ModuleList([nn.Linear(a, experts) for _ in range(tasks)])
        self.towers = nn.ModuleList([mlp(d, d) for _ in range(tasks)])
        self.heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(tasks)])

    def tokens(self, x: Tensor) -> Tensor:
        e = self.bank(x)
        return torch.stack([tower(mix(e, gate(x).softmax(-1)))
                            for gate, tower in zip(self.gates, self.towers)], 1)

    def predict(self, tokens: Tensor) -> Tensor:
        return torch.cat([head(tokens[:, t]) for t, head in enumerate(self.heads)], -1)

    def forward(self, x: Tensor) -> Tensor:
        return self.predict(self.tokens(x))


class SequenceEncoder(nn.Module):
    """One encoder layer, learned positions, zero output for absent histories."""
    def __init__(self, d=D, max_length=16):
        super().__init__()
        self.position = nn.Parameter(torch.randn(max_length, d) * .02)
        layer = nn.TransformerEncoderLayer(d, 3, 2*d, dropout=0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        if x.size(1) > len(self.position):
            raise ValueError('history exceeds configured position capacity')
        if x.size(1) == 0:
            return x
        safe = mask.clone()
        safe[~mask.any(-1), 0] = True
        z = self.encoder(x + self.position[:x.size(1)], src_key_padding_mask=~safe)
        return z * mask.unsqueeze(-1)


def target_pool(q: Tensor, history: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    score = torch.einsum('bd,bld->bl', q, history) / math.sqrt(q.size(-1))
    w = safe_softmax(score, mask)
    return torch.einsum('bl,bld->bd', w, history), w


class DomainNorm(nn.Module):
    """Mixed batches split by domain; singleton groups use saved statistics.

    STAR's shared*domain gamma and shared+domain beta are explicit. Ordinary
    DomNorm uses only domain affine terms. Saved moments are part of state_dict.
    """
    def __init__(self,d,domains,partitioned=False,momentum=.1):
        super().__init__(); self.domains=domains; self.partitioned=partitioned
        self.momentum=momentum
        self.gamma=nn.Parameter(torch.ones(domains,d)); self.beta=nn.Parameter(torch.zeros(domains,d))
        if partitioned:
            self.shared_gamma=nn.Parameter(torch.ones(d)); self.shared_beta=nn.Parameter(torch.zeros(d))
        self.register_buffer('running_mean',torch.zeros(domains,d))
        self.register_buffer('running_var',torch.ones(domains,d))
        self.register_buffer('seen',torch.zeros(domains,dtype=torch.long))

    def forward(self,x,s):
        validate_domain(s,self.domains,len(x)); out=torch.zeros_like(x)
        for domain in range(self.domains):
            selected=s==domain; h=x[selected]
            if not len(h): continue
            if self.training and len(h)>1:
                mean=h.mean(0); var=h.var(0,unbiased=False)
                with torch.no_grad():
                    self.running_mean[domain].lerp_(mean.detach(),self.momentum)
                    self.running_var[domain].lerp_(h.var(0,unbiased=True).detach(),self.momentum)
                    self.seen[domain]+=len(h)
            else:
                mean=self.running_mean[domain]; var=self.running_var[domain]
            gamma=self.gamma[domain]; beta=self.beta[domain]
            if self.partitioned:
                gamma=gamma*self.shared_gamma; beta=beta+self.shared_beta
            out[selected]=(h-mean)/torch.sqrt(var+1e-5)*gamma+beta
        return out


class StarLinear(nn.Module):
    def __init__(self,a,b,domains):
        super().__init__()
        self.shared=nn.Linear(a,b)
        self.domain_weight=nn.Parameter(torch.ones(domains,b,a))
        self.domain_bias=nn.Parameter(torch.zeros(domains,b))

    def forward(self,x,s):
        weight=self.domain_weight[s]*self.shared.weight
        return torch.einsum('boi,bi->bo',weight,x)+self.shared.bias+self.domain_bias[s]


class GeneratedLinear(nn.Module):
    def __init__(self,condition,a,b):
        super().__init__(); self.a,self.b=a,b
        self.generate=nn.Linear(condition,a*b+b)

    def forward(self,x,c):
        params=self.generate(c)
        w=params[:,:self.a*self.b].reshape(-1,self.b,self.a)
        bias=params[:,self.a*self.b:]
        return torch.einsum('boi,bi->bo',w,x)+bias


class LowRank(nn.Module):
    def __init__(self,a,b,domains,rank,scaled=False):
        super().__init__()
        if rank<1 or rank>min(a,b): raise ValueError('rank must lie in [1,min(in,out)]')
        self.A=nn.Parameter(torch.randn(domains,rank,a)*.1)
        self.B=nn.Parameter(torch.zeros(domains,b,rank))
        self.scaled=scaled
        if scaled:
            self.scale=nn.Parameter(torch.randn(domains,b)*.1)
            self.bias=nn.Parameter(torch.zeros(domains,b))

    def forward(self,x,s):
        delta=torch.einsum('bor,bri,bi->bo',self.B[s],self.A[s],x)
        return delta*self.scale[s]+self.bias[s] if self.scaled else delta


def probability_bce(p: Tensor, y: Tensor) -> Tensor:
    return F.binary_cross_entropy(p.clamp(1e-7,1-1e-7),y,reduction='none')
