"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_utils import ExpertBank,mix,mlp
from model_utils import D,TASKS


class STEM(nn.Module):
    def __init__(self,vocab=64,fields=3,k=4,tasks=TASKS,d=D):
        super().__init__()
        self.tasks=tasks
        self.shared_embedding=nn.Embedding(vocab,k)
        self.task_embeddings=nn.ModuleList([nn.Embedding(vocab,k) for _ in range(tasks)])
        self.shared=ExpertBank(fields*k,d,2)
        self.private=nn.ModuleList([ExpertBank(fields*k,d,2) for _ in range(tasks)])
        self.gates=nn.ModuleList([nn.Linear(fields*k,2*(tasks+1)) for _ in range(tasks)])
        self.heads=nn.ModuleList([mlp(d,1) for _ in range(tasks)])

    def forward(self,ids):
        common=self.shared_embedding(ids).flatten(1)
        inputs=[e(ids).flatten(1) for e in self.task_embeddings]
        private=[bank(h) for bank,h in zip(self.private,inputs)]
        shared=self.shared(common)
        result=[]
        for t in range(self.tasks):
            # Foreign outputs are present, but their expert AND embedding gradients stop.
            e=torch.cat([p if j==t else p.detach() for j,p in enumerate(private)]+[shared],1)
            w=self.gates[t](inputs[t]+common).softmax(-1)
            result.append(self.heads[t](mix(e,w)))
        return torch.cat(result,-1)


def main():
    from train_examples import main
    main(default_methods=['stem'])


if __name__ == "__main__":
    main()

