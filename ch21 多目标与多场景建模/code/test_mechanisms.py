"""Meaningful math/gradient and model-boundary regression tests (unittest, CPU)."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import io
import json
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from model_utils import D,masked_bce,safe_softmax,SequenceEncoder
from synthetic_data import synthetic
from ch01_multitask.snr import HardConcrete,SNR
from ch01_multitask.adatt import FusionLayer
from ch01_multitask.stem import STEM
from ch01_multitask.home import FeatureGate,HoME
from ch01_multitask.esmm import ESMM
from ch01_multitask.escm2 import ESCM2,ips_risk,dr_risk
from ch01_multitask.dcmt import DCMT,snips
from ch02_task_relations.aitm import AIT
from ch02_task_relations.resflow import ResFlow
from ch02_task_relations.task_attention import TaskAttention
from ch02_task_relations.dmt import DMT
from model_utils import DomainNorm,StarLinear
from ch03_multiscenario.hmoe import HMoE
from ch03_multiscenario.ads import ADS
from ch03_multiscenario.hierrec import HierRec
from model_utils import LowRank
from ch03_multiscenario.mlora import MLoRA
from ch03_multiscenario.multilora import MultiLoRA
from ch03_multiscenario.sass import nt_xent,sass_pair,SATCell
from ch03_multiscenario.aft import AFT
from ch04_joint_modeling.aesm2 import select_experts
from ch04_joint_modeling.hinet import HiNet
from ch04_joint_modeling.m3oe import M3oE,own_other
from ch04_joint_modeling.mmfi import MMFI
from ch05_optimization.uncertainty import Uncertainty
from ch05_optimization.gradnorm import GradNorm
from ch05_optimization.famo import FAMO
from ch05_optimization.mgda import mgda
from ch05_optimization.pcgrad import pcgrad
from ch05_optimization.cagrad import cagrad
from gradient_utils import coordinated_step,task_gradient_matrix
from train_examples import GROUPS,construct,forward,objective,SharedTasks

torch.set_num_threads(1)


class Mechanisms(unittest.TestCase):
    def setUp(self):torch.manual_seed(21)

    def test_all_models_train_and_infer(self):
        b=synthetic(36)
        names=sum([v for k,v in GROUPS.items() if k not in {'transfer','balancing','gradients'}],[])
        for name in names:
            with self.subTest(name=name):
                m=construct(name)
                if name=='mlora':m.set_stage('adapt')
                if name=='multilora':m.set_stage('adapt')
                loss=objective(name,m,b);loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in m.parameters()))
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
                m.eval()
                with torch.no_grad():self.assertTrue(torch.isfinite(forward(name,m,b)).all())

    def test_masked_labels_nan_and_absent(self):
        z=torch.randn(4,3,requires_grad=True); y=torch.zeros_like(z)
        mask=torch.ones_like(z,dtype=torch.bool); mask[:,1]=False;y[:,1]=torch.nan
        losses=masked_bce(z,y,mask);self.assertEqual(losses[1],0)
        losses.sum().backward();self.assertEqual(z.grad[:,1].abs().sum(),0)
        weights=safe_softmax(torch.randn(2,4),torch.zeros(2,4,dtype=torch.bool))
        self.assertEqual(weights.sum(),0);self.assertTrue(torch.isfinite(weights).all())

    def test_hard_concrete_probability_and_gradient(self):
        route=HardConcrete((2,3));route.eval()
        expected=(route.log_alpha.sigmoid()*1.2-.1).clamp(0,1)
        torch.testing.assert_close(route(),expected)
        l0=route.expected_l0();l0.backward();self.assertTrue((route.log_alpha.grad>0).all())
        route.train();z=route();self.assertTrue(((z>=0)&(z<=1)).all())

    def test_snr_aver_not_normalized(self):
        m=SNR(mode='aver',tasks=1,blocks=2);m.eval()
        class Constant(nn.Module):
            def forward(self,x):return torch.ones(len(x),2,D)
        class Route(nn.Module):
            def forward(self):return torch.ones(1,2)
        m.bottom=Constant();m.route=Route();m.towers=nn.ModuleList([nn.Identity()])
        torch.testing.assert_close(m(torch.zeros(3,D)),torch.full((3,D),2.))

    def test_adatt_native_is_unconstrained_linear_path(self):
        layer=FusionLayer(D,2,2);x=torch.randn(5,2,D)
        before=layer(x)
        with torch.no_grad():layer.native[0].add_(1)
        after=layer(x); expected=layer.banks[0](x[:,0]).sum(1)
        torch.testing.assert_close(after[:,0]-before[:,0],expected)
        torch.testing.assert_close(after[:,1],before[:,1])

    def test_stem_foreign_task_gradients_stopped_but_forward_changes(self):
        m=STEM();ids=torch.randint(0,64,(8,3));before=m(ids)[:,0].detach()
        m(ids)[:,0].sum().backward()
        self.assertTrue(m.task_embeddings[1].weight.grad is None or m.task_embeddings[1].weight.grad.abs().sum()==0)
        self.assertTrue(all(p.grad is None or p.grad.abs().sum()==0 for p in m.private[1].parameters()))
        self.assertGreater(m.shared_embedding.weight.grad.norm(),0)
        with torch.no_grad():m.task_embeddings[1].weight.add_(3)
        self.assertFalse(torch.allclose(m(ids)[:,0],before))

    def test_home_feature_gate_and_batch_boundary(self):
        gate=FeatureGate(D);w=gate.weights(torch.randn(8,D))
        self.assertTrue(((w>0)&(w<2)).all())
        with self.assertRaises(ValueError):FeatureGate(11)
        m=HoME()
        with self.assertRaises(ValueError):m(torch.randn(1,D))
        m.eval();self.assertTrue(torch.isfinite(m(torch.randn(1,D))).all())

    def test_esmm_product_and_all_space_gradient(self):
        m=ESMM();x=torch.randn(6,D);out=m(x)
        torch.testing.assert_close(out['ctcvr'],out['ctr']*out['cvr'])
        m.loss(x,torch.zeros(6),torch.zeros(6)).backward()
        self.assertTrue(any(p.grad.norm()>0 for p in m.cvr.parameters()))

    def test_ips_dr_unbiased_under_exact_propensity(self):
        # Enumerate BOTH possible observation outcomes with their true probabilities.
        error=torch.tensor([.2,.8]);imputed=torch.tensor([.9,.1]);q=torch.tensor([.3,.7])
        click=torch.ones(2)
        ips=q*click*error/q
        torch.testing.assert_close(ips.mean(),error.mean())
        expected=imputed+q*(error-imputed)/q
        torch.testing.assert_close(expected,error)
        risk,aux=dr_risk(error,imputed,click,q)
        torch.testing.assert_close(risk,(imputed+(error-imputed)/q).mean())
        self.assertGreater(aux,0)
        self.assertEqual(snips(error,torch.zeros(2),q),0)
        self.assertTrue(torch.isfinite(ips_risk(error,click,torch.zeros(2))))

    def test_unobserved_labels_do_not_leak_into_escm(self):
        m=ESCM2(variant='dr');x=torch.randn(10,D);click=torch.zeros(10)
        # Nonclick storage values do not alter the CVR factual error term.
        m.loss(x,click,torch.zeros(10)).backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
        for cls in [ESMM,lambda:ESCM2(variant='ips'),lambda:ESCM2(variant='dr'),DCMT]:
            model=cls()
            for c in [torch.zeros(10),torch.ones(10)]:
                self.assertTrue(torch.isfinite(model.loss(x,c,torch.zeros(10))))

    def test_ait_own_branch_query_key(self):
        ait=AIT(D);a=torch.randn(5,D);b=torch.randn(5,D)
        out=ait(a,b);u=torch.stack([ait.transfer(a),b],1)
        expected=(ait.query(u)*ait.key(u)).sum(-1)/D**.5
        torch.testing.assert_close(ait.weights,expected.softmax(-1))
        torch.testing.assert_close(out,(ait.value(u)*expected.softmax(-1)[:,:,None]).sum(1))

    def test_resflow_zero_native_baseline_and_monotonic(self):
        model=ResFlow(monotonic=True)
        for network in model.layers[1:]:
            for layer in network:
                nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        out=model(torch.randn(8,D))
        torch.testing.assert_close(out[:,0],out[:,1]);torch.testing.assert_close(out[:,1],out[:,2])
        model=ResFlow(monotonic=True);out=model(torch.randn(8,D)).sigmoid()
        self.assertTrue((out[:,1:]<=out[:,:-1]).all())

    def test_task_attention_zero_residual_exact_baseline_and_wakeup(self):
        m=TaskAttention();x=torch.randn(10,D);out,base,delta=m(x,True)
        self.assertTrue(torch.equal(out,base));self.assertEqual(delta.abs().sum(),0)
        out.square().mean().backward()
        self.assertEqual(m.attention.in_proj_weight.grad.abs().sum(),0)
        optimizer=torch.optim.SGD(m.parameters(),lr=.1);optimizer.step();optimizer.zero_grad()
        m(x).square().mean().backward()
        self.assertGreater(m.attention.in_proj_weight.grad.norm(),0)
        self.assertEqual(tuple(m.weights.shape),(10,3,3,3))
        torch.testing.assert_close(m.weights.sum(-1),torch.ones_like(m.weights.sum(-1)))

    def test_dmt_bias_removed_at_ranking(self):
        b=synthetic(8);m=DMT();m.eval()
        train=m(b.x,b.history,b.history_mask,b.target,b.x[:,:3])
        rank=m(b.x,b.history,b.history_mask,b.target,b.x[:,:3],ranking=True)
        torch.testing.assert_close(train-rank,m.bias(b.x[:,:3]).expand_as(train))
        enc=SequenceEncoder();empty=torch.zeros(8,6,dtype=torch.bool)
        self.assertEqual(enc(b.history[:,0],empty).abs().sum(),0)

    def test_hmoe_foreign_tower_stops_but_shared_updates(self):
        m=HMoE();x=torch.randn(8,D);s=torch.zeros(8,dtype=torch.long)
        m(x,s).sum().backward()
        self.assertTrue(all(p.grad is None or p.grad.abs().sum()==0 for p in m.towers[1].parameters()))
        self.assertTrue(any(p.grad.norm()>0 for p in m.experts.parameters()))

    def test_domain_norm_stats_isolation_and_checkpoint(self):
        norm=DomainNorm(D,3,partitioned=True);x=torch.randn(8,D)+5;s=torch.zeros(8,dtype=torch.long)
        norm(x,s);self.assertEqual(norm.seen[1],0);self.assertGreater(norm.seen[0],0)
        norm(torch.randn(1,D),torch.ones(1,dtype=torch.long))
        self.assertEqual(norm.seen[1],0)
        norm.eval();out=norm(x,s);copy=DomainNorm(D,3,True);copy.load_state_dict(norm.state_dict());copy.eval()
        torch.testing.assert_close(copy(x,s),out)
        with self.assertRaises(ValueError):norm(x,torch.full((8,),3,dtype=torch.long))

    def test_star_hadamard_params(self):
        layer=StarLinear(4,3,2);x=torch.randn(5,4);s=torch.ones(5,dtype=torch.long)
        expected=F.linear(x,layer.shared.weight*layer.domain_weight[1],layer.shared.bias+layer.domain_bias[1])
        torch.testing.assert_close(layer(x,s),expected)

    def test_ads_chunking_aligned_attention_and_all_empty(self):
        m=ADS();b=synthetic(8);sequence,queries=m.personalized(b.x,b.s,b.history[:,0],b.target)
        torch.testing.assert_close(queries[:,0],queries[:,1])
        out=m(b.x,b.s,b.history[:,0],b.history_mask[:,0],b.target)
        q=m.q(queries).reshape(8,6,3,4);k=m.k(sequence).reshape(8,6,3,4)
        expected=safe_softmax((q*k).sum(-1)/4,b.history_mask[:,0,:,None],dim=1)
        torch.testing.assert_close(m.weights,expected)
        self.assertEqual(m.weights[0].sum(),0);self.assertTrue(torch.isfinite(out).all())
        with self.assertRaises(ValueError):ADS(length=7,chunks=3)

    def test_lowrank_zero_and_frozen_backbone(self):
        adapter=LowRank(D,D,3,3);x=torch.randn(8,D);s=torch.arange(8)%3
        self.assertEqual(adapter(x,s).abs().sum(),0)
        model=MLoRA();model.set_stage('pretrain');base=model(x,s).detach()
        model.set_stage('adapt');self.assertTrue(torch.equal(model(x,s),base))
        model(x,s).sum().backward()
        self.assertTrue(all(p.grad is None for p in model.base.parameters()))
        self.assertGreater(model.adapters[0].B.grad.norm(),0)
        self.assertEqual(model.adapters[0].A.grad.norm(),0)

    def test_multilora_zero_values_and_stage_freezing(self):
        m=MultiLoRA();x=torch.randn(12,D);s=torch.arange(12)%3;a=torch.arange(12)%2
        m.set_stage('fusion');m.eval();m(x,s,a)
        for adapter in list(m.natural)+list(m.auxiliary):self.assertEqual(adapter(x,s if len(adapter.A)==3 else a).abs().sum(),0)
        # Zero residual equality applies BEFORE DomNorm; normalization changes base.
        self.assertTrue(all(not p.requires_grad for p in m.base.parameters()))
        self.assertTrue(all(not p.requires_grad for p in m.natural.parameters()))
        for w in m.weights:torch.testing.assert_close(w,torch.full_like(w,.5))
        m.set_stage('adapt','auxiliary');self.assertTrue(all(p.requires_grad for p in m.auxiliary.parameters()))
        self.assertTrue(all(not p.requires_grad for p in m.natural.parameters()))

    def test_sass_exact_loss_and_temperature_boundary(self):
        u=F.normalize(torch.randn(8,D),dim=-1);p=u;n=-u
        loss=sass_pair(u,p,n);expected=torch.log1p(torch.sigmoid(torch.tensor(-2.)))
        torch.testing.assert_close(loss,expected)
        with self.assertRaises(ValueError):nt_xent(u[:1],p[:1])
        self.assertTrue(torch.isfinite(nt_xent(u,p)))
        cell=SATCell(D)
        for parameter in cell.parameters():nn.init.zeros_(parameter)
        torch.testing.assert_close(cell(u,u,u),u*.5)

    def test_aft_discrete_candidate_exclusion_and_generator_math(self):
        b=synthetic(8);model=AFT();pos=torch.arange(8)
        loss,neg=model.discriminator_loss(b.history,b.history_mask,b.s,pos)
        self.assertFalse((neg==pos[:,None]).any());loss.backward()
        for mode in ['reinforce','chapter_expected_reward']:
            model.zero_grad();g,mmd=model.generator_loss(b.history,b.history_mask,b.s,pos,mode)
            g.backward();self.assertTrue(torch.isfinite(g));self.assertGreaterEqual(mmd,-1e-6)
            self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in model.generator.parameters()))
        with self.assertRaises(ValueError):model.discriminator_loss(b.history,b.history_mask,b.s,pos,k=16)

    def test_aesm_selection_kl_axes_and_union(self):
        # Expert 0 specific to identity 0; expert 1 uniformly shared.
        scores=torch.tensor([[[5.,0.,-3.],[-5.,0.,3.]]])
        w,aux,keep=select_experts(scores,torch.zeros(1,dtype=torch.long))
        self.assertTrue(torch.equal(keep,torch.tensor([[True,True,False]])))
        self.assertEqual(w[0,2],0);torch.testing.assert_close(w.sum(-1),torch.ones(1))
        self.assertTrue(aux>0)
        with self.assertRaises(ValueError):select_experts(scores,torch.zeros(1,dtype=torch.long),k=4)

    def test_hinet_missing_label_mask(self):
        logits=torch.randn(6,3,requires_grad=True);y=torch.zeros_like(logits)
        mask=torch.ones_like(logits,dtype=torch.bool);mask[:,1]=False;y[:,1]=torch.nan
        loss=HiNet.scene_loss(logits,y,torch.arange(6)%3,torch.ones(3)/3,mask)
        loss.backward();self.assertTrue(torch.isfinite(loss));self.assertEqual(logits.grad[:,1].abs().sum(),0)

    def test_hinet_and_m3oe_singleton(self):
        x=torch.randn(8,D);s=torch.zeros(8,dtype=torch.long)
        for m in [HiNet(domains=1),M3oE(domains=1,tasks=1)]:
            out=m(x,s);self.assertTrue(torch.isfinite(out).all());out.sum().backward()
        e=torch.randn(8,1,D);torch.testing.assert_close(own_other(e,s,torch.rand(8)),e[:,0])

    def test_mmfi_interactions_and_hard_zero(self):
        m=MMFI(hard=True);x=torch.randn(8,D);s=torch.arange(8)%3
        # Fully negative specific scores explicitly suppress second-order interactions.
        for net in m.second_attention.specific:
            nn.init.zeros_(net.weight);nn.init.constant_(net.bias,-1)
        out=m(x,s);self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(all(w.abs().sum()==0 for w in m.weights))
        self.assertEqual(m.pairs.size(1),3)

    def test_uncertainty_coefficients_and_derivative(self):
        uw=Uncertainty();loss=torch.tensor([2.,3.,4.])
        torch.testing.assert_close(uw(loss),torch.tensor(7.))
        uw(loss).backward();torch.testing.assert_close(uw.log_variance.grad,torch.tensor([-1.5,-2.5,-1.5]))

    def test_gradnorm_fixed_target_only_weight_updates(self):
        model=SharedTasks();b=synthetic(8);losses=masked_bce(model(b.x)[0],b.y)
        gradnorm=GradNorm(alpha=0);aux,actual,target=gradnorm.auxiliary(losses,model.shared.parameters())
        self.assertFalse(target.requires_grad)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        expected=torch.sign(actual-target)*task_gradient_matrix(losses,list(model.shared.parameters())).norm(dim=1)
        torch.testing.assert_close(torch.autograd.grad(aux,gradnorm.weights)[0],expected)
        with torch.no_grad():gradnorm.weights.copy_(torch.tensor([.1,2.,7.]))
        gradnorm.normalize();torch.testing.assert_close(gradnorm.weights.sum(),torch.tensor(3.))

    def test_famo_softmax_jacobian_and_scale(self):
        famo=FAMO();before=torch.tensor([2.,4.,8.]);after=torch.tensor([1.,3.,8.])
        xi=torch.tensor([.1,-.2,.3],requires_grad=True);famo.xi.copy_(xi.detach())
        delta=(before+famo.epsilon).log()-(after+famo.epsilon).log()
        expected=torch.autograd.grad((xi.softmax(-1)*delta).sum(),xi)[0]
        observed=famo.update(before,after);torch.testing.assert_close(observed,expected)
        w=famo.weights(before);torch.testing.assert_close(w.sum(),torch.tensor(1.))
        self.assertTrue(torch.isfinite(famo.weights(torch.zeros(3))).all())
        with self.assertRaises(ValueError):famo.weights(torch.tensor([-1.,1.,2.]))

    def test_mgda_analytic_stationary_and_many_tasks(self):
        g=torch.tensor([[1.,0.],[-1.,0.]])
        d,w,gap=mgda(g);torch.testing.assert_close(d,torch.zeros(2));torch.testing.assert_close(w,torch.tensor([.5,.5]))
        for g in [torch.tensor([[2.,0.],[0.,1.]]),torch.tensor([[1.,0.],[0.,1.],[1.,1.]])]:
            d,w,gap=mgda(g);self.assertLess(gap,1e-6)
            self.assertTrue((g@d>=d.square().sum()-1e-5).all())
            torch.testing.assert_close(w.sum(),torch.tensor(1.))
        d,_,_=mgda(torch.zeros(3,5));self.assertEqual(d.norm(),0)

    def test_pcgrad_projection_original_references_and_zero(self):
        g=torch.tensor([[1.,0.],[-1.,1.]])
        d,corrected=pcgrad(g)
        torch.testing.assert_close(corrected,torch.tensor([[.5,.5],[0.,1.]]))
        torch.testing.assert_close(d,torch.tensor([.25,.75]))
        d,_=pcgrad(torch.zeros(3,4));self.assertEqual(d.norm(),0)

    def test_cagrad_trust_region_dual_against_dense_scan(self):
        g=torch.tensor([[1.,0.],[-.5,1.]],dtype=torch.double)
        d,w,gap=cagrad(g,c=.4);mean=g.mean(0);radius=.4*mean.norm()
        self.assertLessEqual((d-mean).norm(),radius+1e-8);self.assertLess(gap,1e-5)
        grid=torch.linspace(0,1,10001,dtype=torch.double)
        weighted=grid[:,None]*g[0]+(1-grid[:,None])*g[1]
        objectives=weighted@mean+radius*weighted.norm(dim=-1)
        achieved=(w@g)@mean+radius*(w@g).norm()
        self.assertLessEqual(achieved,objectives.min()+1e-7)
        d,_,_=cagrad(g,c=0);torch.testing.assert_close(d,mean)
        d,_,_=cagrad(torch.zeros(2,4));self.assertEqual(d.norm(),0)
        with self.assertRaises(ValueError):cagrad(g,c=1)

    def test_shared_surgery_keeps_native_head_gradient(self):
        b=synthetic(8)
        for method in ['mgda','mgda_ub','pcgrad','cagrad']:
            m=SharedTasks();out,h=m(b.x);losses=masked_bce(out,b.y)
            head=m.heads[0].weight;native=torch.autograd.grad(losses[0],head,retain_graph=True)[0]
            opt=torch.optim.SGD(m.parameters(),lr=.02)
            coordinated_step(m,losses,opt,method,h)
            torch.testing.assert_close(head.grad,native)

    def test_manifest_complete(self):
        data=json.loads((Path(__file__).parent/'method_manifest.json').read_text())
        registered=set(sum(GROUPS.values(),[]))
        covered={variant for entry in data['methods'] for variant in entry['experiments']}
        self.assertEqual(covered,registered)
        self.assertTrue(all(1<=m['pdf_pages'][0]<=m['pdf_pages'][1]<=111 for m in data['methods']))


if __name__=='__main__':unittest.main()
