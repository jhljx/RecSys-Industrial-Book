"""§30.4.3 Pantheon: detached task embeddings, IPPO rules and moment calibration."""
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import torch
from torch import nn
from torch.nn import functional as F
from common import (
    FEATURE, MultiTaskExperts, STATE, TASKS, candidate_features, datasets, finish,
    launch, mlp, parser, rank_metrics, sample, update, vector
)

PAPER = "cao2025pantheon"


class EnsembleEncoder(nn.Module):
    def __init__(self):
        super().__init__(); self.extra = mlp(STATE+FEATURE, 16); self.fusion = mlp(TASKS*16+16, 1)

    def forward(self, data, ranker):
        x = candidate_features(data)
        representations = ranker(x, representations=True).detach()
        return self.fusion(torch.cat((representations.flatten(-2), self.extra(x)), -1)).sigmoid().squeeze(-1)


def group_auc(scores, labels, observed, done):
    """Group by recorded user-trajectory boundaries; exact ties count as one half."""
    groups = torch.cat((torch.zeros(1), done[:-1])).cumsum(0).long()
    weighted, total = 0., 0
    for group in groups.unique():
        mask = (groups == group)[:, None].expand_as(scores) & observed.bool()
        s, y = scores[mask], labels[mask]
        positive, negative = s[y > .5], s[y <= .5]
        if not len(positive) or not len(negative): continue
        differences = positive[:, None]-negative[None]
        auc = ((differences > 0).float()+.5*(differences == 0).float()).mean()
        weighted += float(auc)*len(s); total += len(s)
    return weighted/max(total, 1)


@torch.no_grad()
def evaluate(model, ranker, data):
    scores = model(data, ranker)
    return torch.tensor([group_auc(scores, data.labels[..., k], data.observed[..., k], data.done) for k in range(TASKS)])


def ippo_decision(base_metrics, reference_metrics, weights, delta):
    if (reference_metrics > base_metrics).all(): return True, weights.clone(), -1
    task = int((base_metrics-reference_metrics).argmax())
    updated = weights.clone(); updated[task] += delta
    return False, updated, task


def calibrate(scores, current_mean, current_std, base_mean, base_std):
    return (scores-current_mean)/current_std.clamp_min(1e-6)*base_std+base_mean


def train(args):
    data, test, source = datasets(args)
    if not 1 <= args.rounds <= 100: raise ValueError("IPPO rounds must be 1..100")
    split = max(8, (int(.75*len(data))//8)*8)
    fit, adapt = data.take(slice(0, split)), data.take(slice(split, None))
    ranker = MultiTaskExperts(ple=False)
    reference = EnsembleEncoder()
    models = [ranker, reference]; before = [vector(m) for m in models]
    ob = torch.optim.Adam(ranker.parameters(), lr=.001)
    for _ in range(args.steps):
        b = sample(fit, args.batch_size)
        prediction = ranker(candidate_features(b))
        base_loss = (F.binary_cross_entropy(prediction, b.labels, reduction="none")*b.observed).sum()/b.observed.sum().clamp_min(1)
        update(ob, base_loss, ranker.parameters())
    # Freeze the independently trained ranker before learning the ensemble.
    for p in ranker.parameters(): p.requires_grad_(False)
    optimizer = torch.optim.Adam(reference.parameters(), lr=.001)
    weights = torch.ones(TASKS)/TASKS
    baseline = copy.deepcopy(reference)
    accepted, changes = 0, []
    for round_index in range(args.rounds):
        for _ in range(args.steps):
            b = sample(fit, args.batch_size)
            scores = reference(b, ranker)
            losses = F.binary_cross_entropy(scores[..., None].expand_as(b.labels), b.labels, reduction="none")*b.observed
            fusion_loss = (losses*weights).sum()/b.observed.sum().clamp_min(1)
            update(optimizer, fusion_loss, reference.parameters())
        base_metrics, reference_metrics = evaluate(baseline, ranker, adapt), evaluate(reference, ranker, adapt)
        replace, weights, task = ippo_decision(base_metrics, reference_metrics, weights, .1/TASKS)
        if replace: baseline = copy.deepcopy(reference); accepted += 1
        changes.append({"round": round_index, "accepted": replace, "adjusted_task": task})
    with torch.no_grad():
        base_scores, current_scores = baseline(adapt, ranker), reference(adapt, ranker)
        raw = reference(test, ranker)
        calibrated = calibrate(raw, current_scores.mean(), current_scores.std(unbiased=False), base_scores.mean(), base_scores.std(unbiased=False))
        metrics = rank_metrics(calibrated, test)
        metrics.update(base_bce=base_loss, fusion_bce=fusion_loss, accepted_rounds=accepted,
                       score_mean=calibrated.mean(), score_std=calibrated.std(unbiased=False))
        for k, value in enumerate(evaluate(reference, ranker, test)): metrics[f"gauc_task_{k}"] = value
    return finish(PAPER, models, before, metrics, args, source, ippo_history=changes, objective_weights=weights.tolist())


if __name__ == "__main__":
    p = parser(__doc__); p.add_argument("--rounds", type=int, default=3); launch(p, train)
