"""Ma et al. (WWW 2020): train a generator against a frozen Top-1 ranker."""
import argparse
import json
import numpy as np


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def exposure(p, scores):
    # Sum over ordered pairs, including repeated draws. Either slot can win.
    strength = np.exp(scores)
    q = strength[:, :, None] / (strength[:, :, None] + strength[:, None, :])
    return 2 * p * (q @ p[:, :, None]).squeeze(-1)


def sample(p, rng):
    return (rng.random((len(p), 1)) > p.cumsum(1)[:, :-1]).sum(1)


def logs(seed=17):
    """[MOCK] Historical displays, binary rewards and independent test contexts."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4608, 5))
    truth = x @ rng.normal(size=(5, 8)) / np.sqrt(5)
    ctr = 1 / (1 + np.exp(-truth))
    scores = truth + rng.normal(size=truth.shape)
    beta = exposure(softmax(x @ rng.normal(size=(5, 8)) * .2), scores)
    a = sample(beta, rng)
    idx = np.arange(len(a)), a
    r = rng.random(len(a)) < ctr[idx]
    return (x[:4096], scores[:4096], a[:4096], r[:4096], beta[idx][:4096]), (
        x[4096:], scores[4096:], ctr[4096:])


def objective(batch, theta, mode, rng, alpha, tau, cap, normalize):
    x, scores, a, reward, beta = batch
    p = softmax(x @ theta)
    rows = np.arange(len(x))
    pa = p[rows, a]
    weight = np.ones_like(pa) if mode == "ce" else np.minimum(pa / beta, cap)
    if normalize:
        weight /= weight.mean()
    # Negative log-probability gradient; never differentiate the weights or draws.
    eye = np.eye(p.shape[1])
    loss, grad = -np.log(pa), p - eye[a]
    if mode == "two":
        total, derivative = np.zeros_like(loss), np.zeros_like(grad)
        for _ in range(tau):
            b = sample(p, rng)
            q = 1 / (1 + np.exp(scores[rows, b] - scores[rows, a]))
            total += q * (loss - alpha * np.log(p[rows, b]))
            derivative += q[:, None] * (grad + alpha * (p - eye[b]))
        loss, grad = total / tau, derivative / tau
    w = weight * reward
    return float(w @ loss / len(x)), x.T @ (w[:, None] * grad) / len(x)


def train(args):
    data, (x, scores, ctr) = logs()
    metrics = {}
    for mode in ("ce", "one", "two"):
        batches, draws = np.random.default_rng(3), np.random.default_rng(4)
        theta = np.zeros((x.shape[1], scores.shape[1]))
        for _ in range(args.steps):
            idx = batches.integers(len(data[0]), size=256)
            batch = tuple(column[idx] for column in data)
            loss, grad = objective(batch, theta, mode, draws, args.alpha,
                                   args.tau, args.cap, args.normalize)
            theta -= .5 * grad
        display = exposure(softmax(x @ theta), scores)
        metrics[mode + "_ctr"] = float((display * ctr).sum(1).mean())
        metrics[mode + "_loss"] = loss
    return dict(status="ok", paper="ma2020off", metrics=metrics,
                training=dict(steps=args.steps, parameter_delta=float(np.linalg.norm(theta))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--tau", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=1.)
    parser.add_argument("--cap", type=float, default=np.inf)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps must be positive")
    if args.tau <= 0 or args.cap <= 0 or not 0 <= args.alpha <= 1:
        parser.error("positive tau and cap required; alpha must be in [0,1]")
    print(json.dumps(train(args), allow_nan=False))
