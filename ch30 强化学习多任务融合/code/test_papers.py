"""Independent mathematical and gradient-path checks for the ten paper modules."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from torch.distributions import Dirichlet

import common
from ch02_rl_fusion import batchrl_mtf as bcq
from ch02_rl_fusion import rmtl
from ch02_rl_fusion import rlur
from ch02_rl_fusion import tscac
from ch02_rl_fusion import xmtf
from ch03_pareto import paperec
from ch03_pareto import pantheon
from ch04_reward_shaping import smorl
from ch04_reward_shaping import grade
from ch05_joint_optimization import unex_rl
import prepare_data


class PaperMechanisms(unittest.TestCase):
    def setUp(self):
        common.seed_all(42); self.data = common.synthetic(16)

    def test_bcq_perturbation_is_local_and_vae_reconstructs_actions(self):
        actor = bcq.Perturbation(.05); a = torch.rand(16, 4).clamp(.1, .9)
        self.assertLessEqual(float((actor(self.data.state, a)-a).abs().max()), .050001)
        vae = bcq.ConditionalVAE(); loss = vae.loss(self.data.state, a)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in vae.encoder.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in vae.decoder.parameters()))

    def test_bcq_chooses_conservative_twin_q_candidate(self):
        class Constant(torch.nn.Module):
            def __init__(self, value): super().__init__(); self.value=value
            def forward(self, s, a): return torch.full((len(s), 1), self.value)
        _, value = bcq.choose(bcq.ConditionalVAE(), bcq.Perturbation(), [Constant(7.), Constant(-2.)], self.data.state)
        torch.testing.assert_close(value, torch.full((16,), -2.))

    def test_rmtl_negative_bce_and_dynamic_weights_have_correct_sign(self):
        labels = torch.tensor([[0., 1.]])
        good = rmtl.negative_bce(torch.tensor([[.01, .99]]), labels)
        bad = rmtl.negative_bce(torch.tensor([[.99, .01]]), labels)
        self.assertTrue((good>bad).all()); self.assertTrue((good<=0).all())
        q = rmtl.TaskCritics()(torch.randn(4, 16), torch.rand(4, 2))
        self.assertTrue((1-.2*q>=1).all())

    def test_rmtl_two_tasks_reach_separate_prediction_towers(self):
        actor = rmtl.PredictionActor(); prediction = actor(torch.randn(4, 16))
        F.binary_cross_entropy(prediction[:, 0], torch.ones(4)).backward()
        self.assertGreater(float(actor.towers[0][0].weight.grad.abs().sum()), 0)
        self.assertEqual(float(actor.towers[1][0].weight.grad.abs().sum()), 0)

    def test_rlur_session_end_is_not_mdp_termination(self):
        discounts = rlur.session_discount(torch.tensor([0., 1., 1.]), torch.tensor([0., 0., 1.]), .8)
        torch.testing.assert_close(discounts, torch.tensor([1., .8, 0.]))

    def test_rlur_cost_increases_with_gap_and_rnd_target_stays_fixed(self):
        cost = rlur.retention_cost(torch.tensor([1., 2.]), torch.tensor([.5, .5]), torch.tensor(2.))
        self.assertGreater(float(cost[1]), float(cost[0]))
        model = rlur.RND(); before = common.vector(model.target)
        model.error(self.data.history).mean().backward()
        self.assertTrue(all(p.grad is None for p in model.target.parameters()))
        torch.testing.assert_close(before, common.vector(model.target))

    def test_tscac_geometric_product_uses_normalized_dual_weights(self):
        models = [tscac.GaussianPolicy(), tscac.GaussianPolicy()]
        s, a = self.data.state, self.data.action
        first = models[0].distribution(s).log_prob(a).sum(-1)
        second = models[1].distribution(s).log_prob(a).sum(-1)
        torch.testing.assert_close(tscac.geometric_log_density(models, s, a, torch.tensor([1., 3.])), .25*first+.75*second)
        torch.testing.assert_close(tscac.geometric_log_density(models, s, a, torch.tensor([10., 30.])), .25*first+.75*second)

    def test_tscac_deterministic_anchor_similarity_is_maximal_at_anchor(self):
        a = torch.rand(5, 4)
        self.assertTrue((tscac.similarity(a, a)>=tscac.similarity(a, a+.5)).all())

    def test_xmtf_monotonic_penalty_detects_reversals(self):
        scores = torch.tensor([[[.1], [.5], [.9]]])
        self.assertEqual(float(xmtf.monotonic_loss(scores, scores)), 0)
        self.assertGreater(float(xmtf.monotonic_loss(scores, -scores)), 0)

    def test_xmtf_outer_derivative_matches_positive_polynomial(self):
        q = torch.rand(3, 4, 4, requires_grad=True); a = torch.rand(3, 4)
        grad, = torch.autograd.grad(xmtf.outer_transform(q, a).sum(), q)
        torch.testing.assert_close(grad, 1+2*a[:, None]*q)
        self.assertTrue((grad>0).all())

    def test_paperec_reward_uses_current_model_gradients(self):
        parameter = torch.tensor([1., 2.], requires_grad=True)
        losses = torch.stack((parameter.square().sum(), (parameter-3).square().sum()))[None]
        balanced = paperec.gradient_reward(losses, [parameter], torch.tensor([[.5, .5]]))
        # Combined gradients: [-1,1]; no surrogate quadratic outside the model.
        torch.testing.assert_close(balanced, torch.tensor([-2.]))
        doubled = paperec.gradient_reward(losses, [parameter], torch.tensor([[1., 1.]]))
        torch.testing.assert_close(doubled, 4*balanced)

    def test_paperec_signed_critic_and_prefix_dependent_actor(self):
        model = paperec.PCritic()
        with torch.no_grad():
            for p in model.head.parameters(): p.zero_()
            model.head[-1].bias.fill_(-1)
        prefix, weights = self.data.items[:, :1], torch.full((16, 1, 2), .5)
        value = model(self.data, prefix, weights, self.data.items[:, 1], weights[:, 0])
        self.assertTrue((value<0).all())
        actor = paperec.PActor()
        action = actor(self.data, prefix, weights, self.data.items[:, 1])
        torch.testing.assert_close(action.sum(-1), torch.ones(16))
        action[:, 0].sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in actor.encoder.gru.parameters()))

    def test_pantheon_stop_gradient_protects_upstream_ranker(self):
        ranker = common.MultiTaskExperts(); fusion = pantheon.EnsembleEncoder()
        fusion(self.data, ranker).sum().backward()
        self.assertTrue(all(p.grad is None for p in ranker.parameters()))
        self.assertTrue(any(p.grad is not None for p in fusion.parameters()))

    def test_pantheon_ippo_accepts_only_all_objective_improvements(self):
        base = torch.tensor([.5, .6]); weights = torch.tensor([.5, .5])
        accept, _, task = pantheon.ippo_decision(base, base+.01, weights, .05)
        self.assertTrue(accept); self.assertEqual(task, -1)
        accept, updated, task = pantheon.ippo_decision(base, torch.tensor([.4, .7]), weights, .05)
        self.assertFalse(accept); self.assertEqual(task, 0)
        torch.testing.assert_close(updated, torch.tensor([.55, .5]))

    def test_pantheon_calibration_aligns_training_moments(self):
        x = torch.tensor([1., 2., 3.]); y = pantheon.calibrate(x, x.mean(), x.std(unbiased=False), torch.tensor(10.), torch.tensor(2.))
        self.assertAlmostEqual(float(y.mean()), 10, places=5)
        self.assertAlmostEqual(float(y.std(unbiased=False)), 2, places=5)

    def test_smorl_targets_choose_one_action_for_all_objectives(self):
        q = torch.tensor([[[1., 9., 0.], [8., 0., 2.]]])
        actual = smorl.scalarized_target(q, torch.zeros(1, 3), torch.zeros(1), torch.tensor([1., 0., 0.]), 1.)
        torch.testing.assert_close(actual, torch.tensor([[8., 0., 2.]]))
        terminal = smorl.scalarized_target(q, torch.ones(1, 3), torch.ones(1), torch.ones(3), 1.)
        torch.testing.assert_close(terminal, torch.ones(1, 3))

    def test_smorl_regularizer_changes_shared_gru_not_serving_head(self):
        model = smorl.SMORL(); sequences = smorl.synthetic_sequences(16, 42)
        logits, q = model(sequences.sequence)
        q.sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.gru.parameters()))
        self.assertTrue(all(p.grad is None for p in model.supervised.parameters()))

    def test_grade_uses_continuous_density_with_policy_parameter_gradients(self):
        model = grade.DirichletPolicy(); distribution = model.distribution(self.data.state, 8)
        action = distribution.sample().detach(); (-distribution.log_prob(action).mean()).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()))
        torch.testing.assert_close(action.sum(-1), torch.ones(16))

    def test_grade_zero_group_rewards_have_zero_advantage(self):
        torch.testing.assert_close(grade.group_advantages(torch.ones(8, 3)), torch.zeros(8, 3))
        rewards = torch.randn(8, 3); advantages = grade.group_advantages(rewards)
        torch.testing.assert_close(advantages.mean(0), torch.zeros(3), atol=1e-6, rtol=0)

    def test_grade_cosine_exploration_and_format_reward_shape(self):
        self.assertEqual(grade.concentration_schedule(0, 20), 15)
        self.assertEqual(grade.concentration_schedule(10, 20), 5)
        self.assertEqual(grade.concentration_schedule(20, 20), 15)
        gate = grade.format_gate(torch.tensor([-.1, 0., .2, .4, .5]))
        self.assertLess(float(gate[0]), 0); self.assertGreater(float(gate[2]), 0); self.assertLess(float(gate[-1]), 0)

    def test_unex_cic_rebuilds_downstream_observations(self):
        cascade = unex_rl.Cascade(); first = torch.full((16, 3, 4), .5); changed = first.clone(); changed[:, 0, 0] = .9
        original, _, _ = cascade(self.data.state, self.data.scores, first)
        rebuilt, _, _ = cascade(self.data.state, self.data.scores, changed)
        self.assertFalse(torch.equal(original[1], rebuilt[1]))
        self.assertFalse(torch.equal(original[2], rebuilt[2]))

    def test_unex_sg_cuts_downstream_actor_path_but_preserves_direct_action(self):
        cascade = unex_rl.Cascade()
        _, actions, _ = cascade(self.data.state, self.data.scores, active=0, stop_gradient=False)
        gradient = torch.autograd.grad(actions[:, -1].sum(), list(cascade.actors[0].parameters()), allow_unused=True)
        self.assertTrue(any(g is not None and g.abs().sum()>0 for g in gradient))
        _, stopped, _ = cascade(self.data.state, self.data.scores, active=0, stop_gradient=True)
        self.assertTrue(stopped[:, 0].requires_grad)
        gradient = torch.autograd.grad(stopped[:, -1].sum(), list(cascade.actors[0].parameters()), allow_unused=True)
        self.assertTrue(all(g is None or g.abs().sum()==0 for g in gradient))

    def test_unex_cqr_conditions_on_category_and_preserves_ties(self):
        reward = torch.tensor([1., 1., 2., 10., 20.]); category = torch.tensor([0, 0, 0, 1, 1])
        mapper = unex_rl.CategoryQuantiles(reward, category)
        normalized = mapper.transform(reward, category)
        self.assertEqual(float(normalized[0]), float(normalized[1]))
        self.assertLess(float(normalized[0]), float(normalized[2]))
        self.assertAlmostEqual(float(normalized[3]), .25)
        self.assertAlmostEqual(float(normalized[4]), .75)

    def test_observed_metric_ignores_unexposed_labels(self):
        score, label, mask = torch.tensor([[.2, .9]]), torch.tensor([[1., 0.]]), torch.tensor([[1., 0.]])
        original = common.ndcg(score, label, mask); label[0, 1] = 1
        torch.testing.assert_close(original, common.ndcg(score, label, mask))

    def test_data_input_does_not_guess_missing_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"bad.npz"; np.savez(path, state=np.zeros((16, 8)))
            with self.assertRaisesRegex(ValueError, "missing NPZ"):
                common.load_npz(path)

    def test_npz_rejects_fractional_candidate_ids(self):
        from dataclasses import fields
        payload = {f.name: getattr(self.data, f.name).numpy() for f in fields(self.data)}
        payload["chosen"] = payload["chosen"].astype(float); payload["chosen"][0] = .5
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"bad.npz"; np.savez(path, **payload)
            with self.assertRaisesRegex(ValueError, "integer field required"):
                common.load_npz(path)

    def test_sequence_npz_rejects_fractional_ids_and_nonbinary_terminal(self):
        from dataclasses import fields
        data = smorl.synthetic_sequences(16, 42)
        payload = {f.name: getattr(data, f.name).numpy() for f in fields(data)}
        payload["diversity_embedding"] = np.ones((12, 16))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"bad.npz"
            payload["action"] = payload["action"].astype(float); payload["action"][0] = .25
            np.savez(path, **payload)
            with self.assertRaisesRegex(ValueError, "invalid sequence field"):
                smorl.load_sequences(path)
            payload["action"] = data.action.numpy(); payload["done"][0] = .25
            np.savez(path, **payload)
            with self.assertRaisesRegex(ValueError, "binary done"):
                smorl.load_sequences(path)

    def test_paperec_attention_depends_on_prefix_item_features(self):
        model = paperec.ListEncoder(); weights = torch.full((16, 2, 2), .5)
        prefix = self.data.items[:, :2].clone().requires_grad_()
        model(self.data, prefix, weights).sum().backward()
        self.assertGreater(float(prefix.grad.abs().sum()), 0)

    def test_paperec_first_position_depends_on_user_history(self):
        model = paperec.ListEncoder()
        self.data.state.requires_grad_()
        model(self.data, torch.empty(16, 0, 8), torch.empty(16, 0, 2)).sum().backward()
        self.assertGreater(float(self.data.state.grad.abs().sum()), 0)

    def test_jsonl_preprocessing_rejects_censored_nonterminal_tail(self):
        with self.assertRaisesRegex(ValueError, "successor missing"):
            prepare_data.prepare([{"user_id": "u", "session_id": "s", "timestamp": 1, "terminated": False}])


if __name__ == "__main__": unittest.main()
