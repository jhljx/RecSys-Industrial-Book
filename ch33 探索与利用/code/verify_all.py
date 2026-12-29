"""[MOCK] Mechanism checks. Run with python3 verify_all.py."""
import numpy as np
from ch01_bandits.bandits import replay
from ch02_contextual.contextual import evaluate, simulate
from ch03_two_stage.two_stage import exposure, objective, softmax
from ch04_pipeline.pipeline import serve


def check_gradient():
    # Compare sampled score gradients to exact differentiation of pair utility.
    rng = np.random.default_rng(31)
    x = np.ones((3, 1))
    s = np.tile([.5, -.4, .9], (3, 1))
    reward = np.array([.1, .7, .4])
    theta = np.array([[.4, -.3, .2]])
    batch = x, s, np.arange(3), reward, np.ones(3) / 3
    _, gradient = objective(batch, theta, "two", rng, 1., 5000, np.inf, False)

    def risk(t):
        return -(exposure(softmax(t), s[:1])[0] @ reward)

    h = 1e-5
    exact = [(risk(theta+h*d) - risk(theta-h*d))/(2*h) for d in np.eye(3)]
    # The chapter's sampled surrogate omits the constant K=2.
    np.testing.assert_allclose(2 * gradient[0], exact, atol=.012)


if __name__ == "__main__":
    check_gradient()
    for method in ("epsilon", "ucb", "ts"):
        assert replay(method, np.ones(2), np.ones((12, 2), int))["clicks"] == 12
    stats = simulate()
    assert abs(stats["ips"] - stats["oracle"]) < .05
    with np.testing.assert_raises(ValueError):
        evaluate(np.array([[1., 0]]), np.array([[0., 1]]), [0], [1])
    for budget in (0, 1):
        shown, left = serve(np.arange(4.), np.ones(4), [1, 1, 1, 0],
                            np.random.default_rng(4), budget)
        assert left == 0 and shown.tolist() == [2, 0 if budget else 1]
    print("mechanism checks passed")
