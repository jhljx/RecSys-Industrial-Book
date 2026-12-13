"""[MOCK] Runnable fixed-seed training; JSON output is evidence, not a benchmark."""
from __future__ import annotations
import argparse
import json
import torch
from torch import nn
from torch.nn import functional as F
from model_utils import D,TASKS,masked_bce,mlp
from synthetic_data import synthetic
from ch01_multitask.snr import SNR
from ch01_multitask.adatt import AdaTT
from ch01_multitask.stem import STEM
from ch01_multitask.home import HoME
from ch01_multitask.esmm import ESMM
from ch01_multitask.escm2 import ESCM2
from ch01_multitask.dcmt import DCMT
from ch02_task_relations.dmt import DMT
from ch02_task_relations.aitm import AITM
from ch02_task_relations.resflow import ResFlow
from ch02_task_relations.task_attention import TaskAttention
from ch03_multiscenario.hmoe import HMoE
from ch03_multiscenario.star import STAR
from ch03_multiscenario.hierrec import HierRec
from ch03_multiscenario.ads import ADS
from ch03_multiscenario.mlora import MLoRA
from ch03_multiscenario.multilora import MultiLoRA
from ch03_multiscenario.aft import AFT
from ch03_multiscenario.sass import SASS
from ch04_joint_modeling.m2m import M2M
from ch04_joint_modeling.aesm2 import AESM2
from ch04_joint_modeling.hinet import HiNet
from ch04_joint_modeling.m3oe import M3oE
from ch04_joint_modeling.mmfi import MMFI
from ch05_optimization.uncertainty import Uncertainty
from ch05_optimization.gradnorm import GradNorm
from ch05_optimization.famo import FAMO
from gradient_utils import coordinated_step

GROUPS={
    'multitask':['snr_trans','snr_aver','adatt_sp','adatt','stem','home'],
    'conversion':['esmm','escm2_ips','escm2_dr','dcmt'],
    'relations':['dmt','aitm','resflow','resflow_monotonic','task_attention'],
    'scenarios':['hmoe','star','hierrec','ads'],
    'lora':['mlora','multilora'],
    'transfer':['aft','sass'],
    'joint':['m2m','aesm2','hinet','m3oe','mmfi','mmfi_hard'],
    'balancing':['uncertainty','gradnorm','famo'],
    'gradients':['mgda','mgda_ub','pcgrad','cagrad'],
}


def construct(name):
    factories={
        'snr_trans':lambda:SNR(mode='trans'),'snr_aver':lambda:SNR(mode='aver'),
        'adatt_sp':lambda:AdaTT(shared=False),'adatt':AdaTT,'stem':STEM,'home':HoME,
        'esmm':ESMM,'escm2_ips':lambda:ESCM2(variant='ips'),'escm2_dr':lambda:ESCM2(variant='dr'),'dcmt':DCMT,
        'dmt':DMT,'aitm':AITM,'resflow':ResFlow,'resflow_monotonic':lambda:ResFlow(monotonic=True),
        'task_attention':TaskAttention,'hmoe':HMoE,'star':STAR,'hierrec':HierRec,'ads':ADS,
        'mlora':MLoRA,'multilora':MultiLoRA,'aft':AFT,'sass':SASS,
        'm2m':M2M,'aesm2':AESM2,'hinet':HiNet,'m3oe':M3oE,'mmfi':MMFI,'mmfi_hard':lambda:MMFI(hard=True),
    }
    return factories[name]()


def forward(name,model,b):
    if name=='stem': return model(b.ids)
    if name in GROUPS['conversion']:
        out=model(b.x)
        return torch.stack([out['ctr'],out['cvr'],out['ctcvr']],-1)
    if name=='dmt': return model(b.x,b.history,b.history_mask,b.target,b.x[:,:3])
    if name=='ads': return model(b.x,b.s,b.history[:,0],b.history_mask[:,0],b.target)
    if name=='m2m': return model(b.x,b.s,b.history[:,0],b.history[:,1],b.history_mask[:,0])
    if name=='multilora': return model(b.x,b.s,b.aux)
    if name in GROUPS['scenarios'] or name in GROUPS['joint'] or name=='mlora': return model(b.x,b.s)
    return model(b.x)


def objective(name,model,b):
    if name in GROUPS['conversion']: return model.loss(b.x,b.click,b.conversion)
    prediction=forward(name,model,b)
    if name=='m2m': return model.poisson_loss(prediction,b.counts)
    target=b.y[:,:prediction.size(1)]; mask=b.label_mask[:,:prediction.size(1)]
    loss=masked_bce(prediction,target,mask).sum()
    if name.startswith('snr'): loss=loss+model.regularization()
    if name=='aesm2': loss=loss+model.auxiliary
    if name=='aitm': loss=loss+.3*model.calibration(prediction)
    if name=='hinet':
        proportions=torch.bincount(b.s,minlength=3).float()/len(b.s)
        loss=model.scene_loss(prediction,b.y,b.s,proportions,b.label_mask)
    return loss


def optimize(model,closure,steps,lr=.015,parameters=None):
    params=list(parameters) if parameters is not None else [p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(params,lr=lr)
    before=[p.detach().clone() for p in params]; initial=None; final=None
    for _ in range(steps):
        model.train(); optimizer.zero_grad(set_to_none=True); loss=closure()
        if initial is None: initial=loss.item()
        if not torch.isfinite(loss): raise AssertionError('nonfinite training objective')
        loss.backward()
        if not any(p.grad is not None and p.grad.abs().sum()>0 for p in params): raise AssertionError('no active training gradient')
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params): raise AssertionError('nonfinite gradient')
        optimizer.step(); final=loss.item()
    updated=sum(not torch.equal(old,p.detach()) for old,p in zip(before,params))
    if not updated: raise AssertionError('no parameter changed')
    return {'first_objective':round(initial,6),'last_objective':round(final,6),'updated_tensors':updated}


def run_model(name,steps):
    torch.manual_seed(210); b=synthetic(); held=synthetic(seed=121); model=construct(name)
    if name=='mlora':
        model.set_stage('pretrain'); pre=optimize(model,lambda:objective(name,model,b),steps)
        model.set_stage('adapt'); report=optimize(model,lambda:objective(name,model,b),steps)
        report['pretrain']=pre
    elif name=='multilora':
        stages=[]
        for stage,direction in [('pretrain','natural'),('adapt','natural'),('adapt','auxiliary'),('fusion','natural')]:
            model.set_stage(stage,direction)
            stages.append({'stage':stage,'direction':direction,**optimize(model,lambda:objective(name,model,b),steps)})
        report={'stages':stages}
    elif name=='m3oe':
        fusion=model.fusion_parameters(); fusion_ids={id(p) for p in fusion}
        network=[p for p in model.parameters() if id(p) not in fusion_ids]
        for p in fusion: p.requires_grad_(False)
        report=optimize(model,lambda:objective(name,model,b),steps,parameters=network)
        for p in network:p.requires_grad_(False)
        for p in fusion:p.requires_grad_(True)
        report['fusion_update']=optimize(model,lambda:objective(name,model,b),steps,parameters=fusion)
    else: report=optimize(model,lambda:objective(name,model,b),steps)
    model.eval()
    with torch.no_grad():
        prediction=forward(name,model,held)
        assert torch.isfinite(prediction).all() and len(prediction)==len(held.x)
        probabilities=prediction if name in GROUPS['conversion'] else prediction.sigmoid()
        report['inference_shape']=list(prediction.shape)
        if name=='m2m':
            report['heldout_poisson_nll']=round(model.poisson_loss(prediction,held.counts).item(),5)
            report['min_rate']=round(prediction.min().item(),5)
        else:
            observed_target=held.y[:,:prediction.size(1)]
            if name in GROUPS['conversion']:
                observed_target=torch.stack([held.click,held.potential,held.conversion],-1)
                report['oracle_cvr_bce']=round(F.binary_cross_entropy(probabilities[:,1],held.potential).item(),5)
            per=F.binary_cross_entropy(probabilities,observed_target,reduction='none')
            report['heldout_bce']=round(per.mean().item(),5)
            report['heldout_task_bce']=[round(v,5) for v in per.mean(0).tolist()]
            report['heldout_scene_bce']={str(s):round(per[held.s==s].mean().item(),5) for s in range(3)}
        if name=='task_attention':report['residual_norm']=round(model(held.x,True)[2].norm().item(),5)
        if name=='resflow_monotonic':assert (probabilities[:,1:]<=probabilities[:,:-1]+1e-7).all()
        if name=='dcmt':report['complement_error']=round((1-model(held.x)['cvr']-model(held.x)['cf_cvr']).abs().mean().item(),5)
    return {'method':name,**report}


def run_transfer(name,steps):
    torch.manual_seed(210); b=synthetic(); model=construct(name)
    if name=='sass':
        pre=optimize(model,lambda:model.pretrain_loss(b.x,b.target,b.s,(b.s+1)%3),steps)
        fine=optimize(model,lambda:model.finetune_loss(b.x,b.target,b.target.roll(1,0),b.s),steps)
        model.eval()
        with torch.no_grad():out=model(b.x,b.target,b.s); assert torch.isfinite(out).all()
        return {'method':name,'pretrain':pre,'finetune':fine,'mean_positive_cosine':round(out.mean().item(),5)}
    positive=torch.arange(len(b.x))%16
    gen_optimizer=torch.optim.Adam(model.generator.parameters(),lr=.01)
    disc_optimizer=torch.optim.Adam(model.discriminator.parameters(),lr=.01)
    records=[]; g_before=[p.detach().clone() for p in model.generator.parameters()]
    d_before=[p.detach().clone() for p in model.discriminator.parameters()]
    for _ in range(steps):
        disc_optimizer.zero_grad(set_to_none=True)
        loss,negative=model.discriminator_loss(b.history,b.history_mask,b.s,positive)
        assert not (negative==positive[:,None]).any(); loss.backward(); disc_optimizer.step()
        gen_optimizer.zero_grad(set_to_none=True)
        gen,mmd=model.generator_loss(b.history,b.history_mask,b.s,positive)
        gen.backward(); gen_optimizer.step()
        assert torch.isfinite(gen) and torch.isfinite(loss)
        records.append((loss.item(),gen.item(),mmd.item()))
    assert any(not torch.equal(p,old) for p,old in zip(model.generator.parameters(),g_before))
    assert any(not torch.equal(p,old) for p,old in zip(model.discriminator.parameters(),d_before))
    model.eval()
    with torch.no_grad():scores=model.scores(b.history,b.history_mask,b.s);assert torch.isfinite(scores).all()
    # Exercise chapter-formula mode as a separate gradient path; do not label it REINFORCE.
    formula,mmd=model.generator_loss(b.history,b.history_mask,b.s,positive,mode='chapter_expected_reward')
    assert torch.isfinite(formula)
    return {'method':name,'first_D_G_MMD':records[0],'last_D_G_MMD':records[-1],'chapter_formula_loss':formula.item(),'inference_shape':list(scores.shape)}


class SharedTasks(nn.Module):
    def __init__(self):
        super().__init__(); self.shared=mlp(D,D)
        self.heads=nn.ModuleList([nn.Linear(D,1) for _ in range(TASKS)])

    def forward(self,x):
        h=self.shared(x); return torch.cat([f(h) for f in self.heads],-1),h


def run_optimizer(name,steps):
    torch.manual_seed(210); b=synthetic(); model=SharedTasks()
    optimizer=torch.optim.SGD(model.parameters(),lr=.03)
    if name=='uncertainty':
        balance=Uncertainty(); optimizer=torch.optim.Adam(list(model.parameters())+list(balance.parameters()),lr=.01)
    elif name=='gradnorm':
        balance=GradNorm(); weight_optimizer=torch.optim.SGD([balance.weights],lr=.02)
    elif name=='famo':balance=FAMO()
    first=None; report={}
    for _ in range(steps):
        logits,h=model(b.x); losses=masked_bce(logits,b.y,b.label_mask)
        if name=='uncertainty':
            # Last target is a [MOCK] continuous quantity, exercising mixed likelihoods.
            losses=torch.cat([losses[:2],F.mse_loss(logits[:,2],b.x[:,3]).reshape(1)])
        if first is None:first=losses.detach().tolist()
        if name in GROUPS['gradients']:
            report=coordinated_step(model,losses,optimizer,name,h)
        else:
            optimizer.zero_grad(set_to_none=True)
            if name=='uncertainty': objective=balance(losses)
            elif name=='gradnorm':
                auxiliary,_,_=balance.auxiliary(losses,model.shared.parameters())
                weight_optimizer.zero_grad(set_to_none=True)
                balance.weights.grad=torch.autograd.grad(auxiliary,balance.weights)[0]
                weight_optimizer.step();balance.normalize()
                objective=(balance.weights.detach()*losses).sum()
            else:objective=(balance.weights(losses)*losses).sum()
            before=losses.detach(); objective.backward();optimizer.step()
            if name=='famo':
                with torch.no_grad():after=masked_bce(model(b.x)[0],b.y,b.label_mask)
                balance.update(before,after)
    with torch.no_grad():final=masked_bce(model(b.x)[0],b.y,b.label_mask)
    if name=='uncertainty':report['weights']=balance.weights().detach().tolist()
    elif name=='gradnorm':report['weights']=balance.weights.detach().tolist()
    elif name=='famo':report['weights']=balance.weights(final).tolist();report['xi']=balance.xi.tolist()
    elif isinstance(report.get('weights'),torch.Tensor):report['weights']=report['weights'].tolist()
    return {'method':name,'initial_task_losses':first,'final_classification_losses':final.tolist(),**report}


def run(names,steps=8,emit=True):
    torch.set_num_threads(1); results=[]
    for name in names:
        if name in GROUPS['transfer']:report=run_transfer(name,steps)
        elif name in GROUPS['balancing']+GROUPS['gradients']:report=run_optimizer(name,steps)
        else:report=run_model(name,steps)
        results.append(report)
        if emit:print(json.dumps(report,ensure_ascii=False),flush=True)
    return results


def main(default_group=None, default_methods=None):
    parser=argparse.ArgumentParser(description=__doc__)
    if default_methods is None:
        parser.add_argument('--group',choices=list(GROUPS),default=default_group)
    else:
        parser.set_defaults(group=default_group)
    parser.add_argument('--method',choices=default_methods or sum(GROUPS.values(),[]))
    parser.add_argument('--steps',type=int,default=20)
    parser.add_argument('--smoke',action='store_true',help='four CPU steps per training stage')
    args=parser.parse_args()
    if args.steps<1:parser.error('steps must be positive')
    names=[args.method] if args.method else (default_methods or (GROUPS[args.group] if args.group else sum(GROUPS.values(),[])))
    run(names,4 if args.smoke else args.steps)


if __name__=='__main__':main()
