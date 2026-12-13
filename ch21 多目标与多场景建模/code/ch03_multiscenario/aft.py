"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import mlp,safe_softmax,validate_domain
from model_utils import D,DOMAINS


def transformer(d):
    layer=nn.TransformerEncoderLayer(d,3,2*d,dropout=0,batch_first=True)
    return nn.TransformerEncoder(layer,1,enable_nested_tensor=False)


class ConvE(nn.Module):
    """Small actual 2D convolution with alternating rows from entity/relation."""
    def __init__(self,d):
        super().__init__()
        if d%3: raise ValueError('ConvE teaching width must be divisible by 3')
        self.d=d; self.conv=nn.Conv2d(1,4,kernel_size=(2,2))
        self.project=nn.Linear(4*(2*(d//3)-1)*2,d)

    def forward(self,entity,relation):
        b=len(entity)
        # [row(e,0),row(r,0),row(e,1),row(r,1), ...]
        grid=torch.stack([entity.reshape(b,-1,3),relation.reshape(b,-1,3)],2).flatten(1,2)
        return self.project(torch.relu(self.conv(grid[:,None])).flatten(1))


class AFTGenerator(nn.Module):
    def __init__(self,d,domains):
        super().__init__(); self.scene=nn.Embedding(domains,d)
        self.cross=transformer(d); self.project=mlp(d,d)

    def forward(self,hist,mask,s,mask_target=False):
        valid=mask.clone()
        if mask_target:
            rows=torch.arange(len(hist),device=hist.device)
            # Fixed alternating positions makes a reproducible local experiment.
            valid[rows,s,::2]=False
        # Zero [MASK] positions count in average denominator; padded positions do not.
        pooled=(hist*valid[:,:,:,None]).sum(2)/mask.sum(2).clamp_min(1)[:,:,None]
        z=self.cross(pooled); target=pooled[torch.arange(len(hist)),s]+self.scene(s)
        w=(z*target[:,None]).sum(-1).softmax(-1)
        return self.project((z*w[:,:,None]).sum(1))


class AFTDiscriminator(nn.Module):
    def __init__(self,d,domains):
        super().__init__(); self.scene=nn.Embedding(domains,d)
        self.items_cross=transformer(d); self.domains_cross=transformer(d)
        self.item_compress=nn.Linear(domains*d,d); self.domain_compress=nn.Linear(domains*d,d)
        self.generic=ConvE(d); self.specific=ConvE(d); self.relation=nn.Linear(2*d,d)

    def forward(self,hist,mask,s):
        pooled=(hist*mask[:,:,:,None]).sum(2)/mask.sum(2).clamp_min(1)[:,:,None]
        count=mask.sum(2).float(); beta=count/count.sum(-1,keepdim=True).clamp_min(1)
        domains=self.scene.weight[None]*beta[:,:,None]
        # Compression to width D before ConvE is an explicit teaching simplification.
        items=self.item_compress(self.items_cross(pooled).flatten(1))
        domain=self.domain_compress(self.domains_cross(domains).flatten(1))
        generic=self.generic(items,domain)
        target=pooled[torch.arange(len(hist)),s]
        return self.specific(generic,self.relation(torch.cat([self.scene(s),target],-1)))


class AFT(nn.Module):
    def __init__(self,d=D,domains=DOMAINS,candidates=16):
        super().__init__(); self.domains=domains
        self.generator=AFTGenerator(d,domains); self.discriminator=AFTDiscriminator(d,domains)
        self.catalog=nn.Parameter(torch.randn(domains,candidates,d)*.2,requires_grad=False)

    def scores(self,hist,mask,s):
        validate_domain(s,self.domains,len(hist)); item=self.catalog[s]
        user=self.discriminator(hist,mask,s)
        return torch.einsum('bd,bcd->bc',user,item)

    def generator_loss(self,hist,mask,s,positive,mode='reinforce'):
        user=self.generator(hist,mask,s,mask_target=True); item=self.catalog[s]
        logits=torch.einsum('bd,bcd->bc',user,item)
        allowed=~F.one_hot(positive,item.size(1)).bool()
        policy=safe_softmax(logits,allowed)
        reward=self.scores(hist,mask,s).sigmoid().detach()
        if mode=='reinforce':
            action=torch.multinomial(policy,1)
            selected=policy.gather(1,action).clamp_min(1e-12)
            gain=reward.gather(1,action)-((policy*reward).sum(-1,keepdim=True)).detach()
            objective=-(selected.log()*gain).mean()
        elif mode=='chapter_expected_reward':
            # Displayed chapter target -mean(p_g Q) on a complete finite catalog.
            objective=-(logits.sigmoid()*reward*allowed).sum()/allowed.sum()
        else: raise ValueError('unknown AFT generator objective')
        # Differentiable finite-catalog kernel MMD^2 (not a top-k straight-through trick).
        distance=(item[:,:,None]-item[:,None,:]).square().sum(-1)
        kernel=torch.exp(-distance/2)
        true=F.one_hot(positive,item.size(1)).float()
        difference=policy-true
        mmd=torch.einsum('bc,bck,bk->b',difference,kernel,difference).mean()
        return objective-.02*mmd, mmd

    def discriminator_loss(self,hist,mask,s,positive,k=5):
        with torch.no_grad():
            user=self.generator(hist,mask,s,mask_target=True)
            logits=torch.einsum('bd,bcd->bc',user,self.catalog[s])
            logits.scatter_(1,positive[:,None],-torch.inf)
            if k<1 or k>=logits.size(1): raise ValueError('top-k must leave positive excluded')
            negative=logits.topk(k,dim=-1).indices
        scores=self.scores(hist,mask,s)
        pos=F.softplus(-scores.gather(1,positive[:,None]))
        neg=F.softplus(scores.gather(1,negative))
        return (pos.sum()+neg.sum())/(len(scores)*(k+1)),negative


def main():
    from train_examples import main
    main(default_methods=['aft'])


if __name__ == "__main__":
    main()

