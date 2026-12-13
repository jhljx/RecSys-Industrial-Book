"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import mlp,safe_softmax
from model_utils import D,DOMAINS


class ADS(nn.Module):
    def __init__(self,d=D,domains=DOMAINS,length=6,chunks=3,heads=3,eta=2.):
        super().__init__()
        if length%chunks or d%heads: raise ValueError('length/chunks and width/heads must divide')
        self.d,self.length,self.chunks,self.heads,self.eta=d,length,chunks,heads,eta
        self.scene=nn.Embedding(domains,d)
        self.weight_private=mlp(2*d,d*d); self.bias_private=mlp(2*d,d)
        self.weight_shared=nn.Parameter(torch.eye(d))
        self.query_private=mlp(3*d,chunks*d)
        self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False); self.v=nn.Linear(d,d,bias=False)
        self.head=mlp(3*d,1)

    def personalized(self,x,s,history,target):
        if history.size(1)!=self.length: raise ValueError('ADS uses fixed padded history capacity')
        condition=torch.cat([self.scene(s),x],-1)
        weight=self.eta*self.weight_shared*self.weight_private(condition).sigmoid().reshape(-1,self.d,self.d)
        sequence=torch.einsum('bld,bod->blo',history,weight)+self.bias_private(condition)[:,None]
        private=self.query_private(torch.cat([condition,target],-1)).reshape(-1,self.chunks,self.d)
        queries=private.repeat_interleave(self.length//self.chunks,dim=1)+target[:,None]
        return sequence,queries

    def forward(self,x,s,history,mask,target):
        sequence,queries=self.personalized(x,s,history,target)
        b,l,_=sequence.shape; h=self.heads; width=self.d//h
        q=self.q(queries).reshape(b,l,h,width)
        k=self.k(sequence).reshape(b,l,h,width); v=self.v(sequence).reshape(b,l,h,width)
        # ADS chapter uses d_A (NOT sqrt(d_A)); match positions only, no LxL matrix.
        scores=(q*k).sum(-1)/width
        self.weights=safe_softmax(scores,mask[:,:,None],dim=1)
        interest=(self.weights.unsqueeze(-1)*v).sum(1).flatten(1)
        return self.head(torch.cat([x,target,interest],-1))


def main():
    from train_examples import main
    main(default_methods=['ads'])


if __name__ == "__main__":
    main()

