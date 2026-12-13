"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import MMoE,SequenceEncoder,mlp
from model_utils import D,TASKS


class DMT(nn.Module):
    def __init__(self,d=D,tasks=TASKS):
        super().__init__()
        self.encoders=nn.ModuleList([SequenceEncoder(d) for _ in range(3)])
        self.decoders=nn.ModuleList([nn.MultiheadAttention(d,3,dropout=0,batch_first=True) for _ in range(3)])
        self.mmoe=MMoE(4*d,d,tasks)
        self.bias=mlp(3,1)

    def utility(self,x,hist,mask,target):
        interests=[]
        for i,(enc,dec) in enumerate(zip(self.encoders,self.decoders)):
            z=enc(hist[:,i],mask[:,i]); valid=mask[:,i].clone()
            valid[~valid.any(-1),0]=True
            pooled,_=dec(target[:,None],z,z,key_padding_mask=~valid)
            interests.append(pooled[:,0]*mask[:,i].any(-1,keepdim=True))
        return self.mmoe(torch.cat([x]+interests,-1))

    def forward(self,x,hist,mask,target,bias_features,ranking=False):
        utility=self.utility(x,hist,mask,target)
        return utility if ranking else utility+self.bias(bias_features)


def main():
    from train_examples import main
    main(default_methods=['dmt'])


if __name__ == "__main__":
    main()

