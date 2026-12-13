"""[MOCK] CPU teaching implementation; see README.md for mechanism boundaries."""
from __future__ import annotations
import torch
from torch import Tensor, nn



def check_gradients(g: Tensor):
    if g.ndim!=2 or g.size(0)==0 or not torch.isfinite(g).all():
        raise ValueError('gradients must be a finite nonempty [tasks,parameters] tensor')


def simplex_projection(v: Tensor):
    u=v.sort(descending=True).values; css=u.cumsum(0)-1
    positions=torch.arange(1,len(v)+1,device=v.device,dtype=v.dtype)
    active=u-css/positions>0
    rho=active.nonzero()[-1,0]
    return (v-css[rho]/positions[rho]).clamp_min(0)


def task_gradient_matrix(losses: Tensor,parameters: list[nn.Parameter]):
    """None gradients occupy zero coordinates; preserve parameter ordering."""
    rows=[]
    for loss in losses:
        values=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
        rows.append(torch.cat([torch.zeros_like(p).flatten() if v is None else v.detach().flatten()
                               for p,v in zip(parameters,values)]))
    return torch.stack(rows)


def assign_gradient(parameters,direction):
    offset=0
    for p in parameters:
        p.grad=direction[offset:offset+p.numel()].reshape_as(p).clone(); offset+=p.numel()
    if offset!=len(direction): raise ValueError('gradient layout mismatch')


def coordinated_step(model,losses,optimizer,method='pcgrad',representation=None):
    """Native head gradients remain unweighted; only shared gradients are replaced."""
    from ch05_optimization.mgda import mgda
    from ch05_optimization.pcgrad import pcgrad
    from ch05_optimization.cagrad import cagrad
    shared=list(model.shared.parameters()); optimizer.zero_grad(set_to_none=True)
    matrix=task_gradient_matrix(losses,shared)
    if method=='mgda_ub':
        if representation is None: raise ValueError('MGDA-UB requires shared representation')
        rows=torch.stack([torch.autograd.grad(loss,representation,retain_graph=True)[0].detach().flatten()
                          for loss in losses])
        _,weights,gap=mgda(rows); direction=weights@matrix
    elif method=='mgda': direction,weights,gap=mgda(matrix)
    elif method=='cagrad': direction,weights,gap=cagrad(matrix)
    elif method=='pcgrad': direction,_=pcgrad(matrix); weights=None; gap=0.
    else: raise ValueError('unknown gradient coordinator')
    # Sum gives each independent head its own unscaled loss gradient.
    losses.sum().backward(); assign_gradient(shared,direction); optimizer.step()
    return {'norm':direction.norm().item(),'gap':gap,'weights':weights}
