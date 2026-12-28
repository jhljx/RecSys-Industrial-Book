"""Core mathematical and data-boundary invariants for the [MOCK] examples."""
import math
import random
import unittest

from ch01_reward_critic.reward_mdp import Transition, allocate_delayed, normalize_watch, retention_cost, td_target
from ch01_reward_critic.multi_critic import dual_update, fit_critics, policy_return, reward, train
from ch03_pareto.pareto_group import advantages, clipped_coefficient, dirichlet, dot, group_search, min_norm, pareto_demo


class RewardTests(unittest.TestCase):
    def test_true_terminal_never_bootstraps(self):
        for next_value in (None, 1e6, float("nan")):
            self.assertEqual(td_target(Transition(2, next_value, terminated=True)), 2)

    def test_session_end_is_not_mdp_end(self):
        self.assertAlmostEqual(td_target(Transition(1, 10)), 11)
        self.assertAlmostEqual(td_target(Transition(1, 10, session_end=True)), 10)
        self.assertAlmostEqual(td_target(Transition(1, 10), mode="request"), 10)

    def test_missing_join_is_censored(self):
        with self.assertRaisesRegex(ValueError, "quarantine"):
            td_target(Transition(1, None, session_end=True))

    def test_delayed_event_conservation(self):
        result = allocate_delayed(7, [1, 2, 4])
        self.assertEqual(result, [1, 2, 4])
        with self.assertRaises(ValueError):
            allocate_delayed(7, [0, 0])

    def test_scaling_and_retention_cost_direction(self):
        self.assertEqual(normalize_watch(0), 0)
        self.assertEqual(normalize_watch(1e9), 1)
        self.assertLess(retention_cost(2, 0.5), retention_cost(12, 0.5))
        self.assertEqual(retention_cost(12, 1), 3)
        with self.assertRaises(ValueError):
            normalize_watch(-1)


class CriticTests(unittest.TestCase):
    def test_independent_critic_targets(self):
        q = fit_critics(120, 0.9, 42)
        for m in range(2):
            for a in range(3):
                self.assertAlmostEqual(q[m][1][a], reward(1, a)[m], places=9)
                self.assertAlmostEqual(q[m][0][a], reward(0, a)[m] + 0.9 * reward(1, 1)[m], places=8)
        self.assertIsNot(q[0], q[1])
        self.assertNotEqual(q[0][0][0], q[1][0][0])

    def test_dual_sign_and_projection(self):
        self.assertGreater(dual_update(1, 0.5, 1), 1)
        self.assertLess(dual_update(1, 1.5, 1), 1)
        self.assertEqual(dual_update(0, 2, 1), 0)

    def test_feasible_selection_and_infeasibility(self):
        result = train()
        self.assertTrue(result["constraint_satisfied"])
        self.assertGreaterEqual(policy_return(tuple(result["selected_policy"]))[1], 1.2)
        unconstrained = train(floor=0)
        self.assertGreaterEqual(unconstrained["selected_return"][0], result["selected_return"][0])
        with self.assertRaisesRegex(ValueError, "infeasible"):
            train(floor=5)


class ParetoGroupTests(unittest.TestCase):
    def test_opposed_and_identical_gradients(self):
        weight, direction = min_norm([1, 0], [-1, 0])
        self.assertEqual(weight, 0.5)
        self.assertEqual(direction, [0, 0])
        self.assertEqual(min_norm([2, 1], [2, 1]), (0.5, [2, 1]))

    def test_common_descent_condition(self):
        for g1, g2 in [([3, 2], [-1, 4]), ([1, 0], [0, 1]), ([3, 0], [1, 0])]:
            weight, direction = min_norm(g1, g2)
            self.assertTrue(0 <= weight <= 1)
            for gradient in (g1, g2):
                self.assertGreaterEqual(dot(gradient, direction) + 1e-10, dot(direction, direction))

    def test_backtracking_and_stationarity(self):
        result = pareto_demo()
        self.assertEqual(result["status"], "common_descent")
        self.assertGreater(result["backtracking_trials"], 1)
        self.assertTrue(all(a < b for a, b in zip(result["loss_after"], result["loss_before"])))
        stationary = pareto_demo(True)
        self.assertEqual(stationary["status"], "stationary_no_update")
        self.assertEqual(stationary["point_before"], stationary["point_after"])

    def test_group_standardization_and_ties(self):
        relative = advantages([1, 2, 3])
        self.assertAlmostEqual(sum(relative), 0)
        self.assertAlmostEqual(sum(x*x for x in relative) / 3, 1)
        self.assertEqual(advantages([7, 7]), [0, 0])
        with self.assertRaises(ValueError):
            advantages([7])

    def test_clipping_sign(self):
        self.assertEqual(clipped_coefficient(1.3, 1), 0)
        self.assertEqual(clipped_coefficient(0.7, -1), 0)
        self.assertAlmostEqual(clipped_coefficient(0.7, 1), 0.7)
        self.assertAlmostEqual(clipped_coefficient(1.3, -1), -1.3)

    def test_dirichlet_simplex_and_concentration(self):
        variances = []
        for concentration in (2, 80):
            rng = random.Random(42)
            samples = [dirichlet(rng, [0.5, 0.5], concentration) for _ in range(2000)]
            self.assertTrue(all(all(x >= 0 for x in w) and abs(sum(w) - 1) < 1e-12 for w in samples))
            mean = sum(w[0] for w in samples) / len(samples)
            self.assertLess(abs(mean - 0.5), 0.03)
            variances.append(sum((w[0] - mean)**2 for w in samples) / len(samples))
        self.assertGreater(variances[0], variances[1] * 10)
        with self.assertRaises(ValueError):
            dirichlet(random.Random(42), [0.5, 0.5], 0)

    def test_policy_training_and_tied_no_update(self):
        result = group_search()
        self.assertGreater(result["final_expected_utility"], result["initial_expected_utility"])
        tied = group_search(tied=True)
        self.assertEqual(tied["probabilities"], [0.125] * 8)
        self.assertEqual(tied["zero_advantage_groups"], 30)


if __name__ == "__main__":
    unittest.main()
