# Chapter 30: reinforcement learning for multi-task fusion

Three CPU-only examples teach modeling and optimization mechanics with **[MOCK] synthetic data**. They are not paper reproductions or production integrations. Python 3.10+ and the standard library are sufficient; no downloads, GPU, or dependency installation are required.

Chinese section-PDF page references were checked against the updated PDF on 2026-12-28: section 30.1.1 starts on page 1; 30.2.1–30.2.3 on pages 4, 5 and 6; RMTL / RLUR / TSCAC on pages 11, 15 and 17; 30.4.1 / PAPERec on pages 25 / 26; GRADE on page 36; and 30.7 on page 43. These count from the first page of the chapter PDF, not the full book. The final English volume split has 41 pages: 30.1.1 starts on page 2; 30.2.1–30.2.3 on pages 4, 5 and 6; RMTL / RLUR / TSCAC on pages 10, 14 and 16; 30.4.1 / PAPERec on page 24; GRADE on page 33; and 30.7 on page 39.

| Source | Sections | What to inspect |
| --- | --- | --- |
| reward_mdp.py | 30.1.1, 30.2.1–30.2.3, 30.3.3, 30.7 | Heavy-tail reward scaling, conserved delayed credit, true terminal masks, cross-session discounting and censored joins. |
| multi_critic.py | 30.1.2, 30.2.2, 30.3.2–30.3.4 | Independent task critics, fusion-based item selection, projected dual updates and explicit finite-policy feasibility. |
| pareto_group.py | 30.4.1–30.4.2, 30.5.2 | Analytic two-task gradient coordination, finite-step backtracking, Dirichlet exploration and clipped group-relative updates. |
| test_mechanisms.py | Core mechanisms | Fifteen tests of terminal masks, feasibility, dual signs, common descent, concentration and zero-information groups. |
| verify_all.py | Executable verification | Twelve isolated normal/rejected CLI paths, bounded timeouts, JSON assertions and mechanism tests. |

Run from this directory:

```bash
python3 -B reward_mdp.py
python3 -B multi_critic.py
python3 -B pareto_group.py
python3 -B verify_all.py
```

All examples emit JSON and write no artifacts. Invalid input exits with code 2 and an explanatory error. Seeds default to 42. The verifier uses 15-second CLI and 30-second test timeouts.

`reward_mdp.py` consumes synthetic watch times, an eligibility vector and transitions. Its outputs separate positive watch reward from normalized return-delay **cost**. Eligibility allocation conserves one delayed event but does not establish causal attribution. A session boundary is not true MDP termination: discount is one inside a session and gamma across sessions. Missing nonterminal successors are censored and rejected; they are never silently relabeled terminal.

`multi_critic.py` ranks three items under three fusion configurations over two requests. Independent tables learn vector returns with frozen batch targets. The primary objective is watch return subject to an auxiliary interaction floor. Projected dual training can violate the floor; the final result explicitly enumerates nine policies and selects a feasible one in the known toy environment. This finite selection cannot be applied as a production guarantee. It does not implement RMTL's BCE reweighting or TSCAC's two-stage KL constraints.

`pareto_group.py` first solves the two-gradient minimum-norm simplex problem exactly. Backtracking accepts only a finite update improving at least one loss without worsening either. A zero combined gradient causes no update; neither condition proves global Pareto optimality. The second part samples an eight-action fusion library from a Dirichlet distribution, then trains a categorical policy with standardized within-group rewards and clipped probability ratios. This discrete surrogate does not learn a continuous Dirichlet policy. It omits GRADE's LambdaLoss pretraining, actual NDCG, prior/format rewards and reference-policy KL, as well as PAPERec's sequential Actor-Critic architecture.

Parameter and boundary experiments:

```bash
python3 -B multi_critic.py --floor 0
python3 -B multi_critic.py --floor 1.8
python3 -B pareto_group.py --concentration 2
python3 -B pareto_group.py --concentration 80
python3 -B pareto_group.py --scenario stationary
python3 -B pareto_group.py --scenario tied
# Expected failures: exit 2
python3 -B reward_mdp.py --scenario missing-next
python3 -B reward_mdp.py --scenario zero-credit
python3 -B multi_critic.py --floor 5
python3 -B pareto_group.py --concentration 0
python3 -B pareto_group.py --group-size 1
```

Actual CPU verification on 2026-12-28 passed all twelve CLI cases and fifteen mechanism tests. Default TD targets were `[2.2, 2.1, 0.5]`. A floor of 1.2 selected policy `[1,1]`, yielding `[1.285,1.375]`; a floor of 5 was rejected because the maximum auxiliary return was 1.855. Pareto losses decreased from `[2.5,2.5]` to `[0.5,0.5]` after three backtracking trials. Default group-search expected synthetic utility increased from 0.928579 to 0.996422; tied groups kept all eight probabilities at 0.125. These numbers are teaching observations, not business-effect estimates.

The sibling `code-descriptions.en.json` contains source descriptions and SHA-256 values for the Chinese README labels, ready for review by the bilingual publication workflow. The code-sync workflow validates and merges these descriptions into the public locale index. Real reward maturity, attribution rules, behavior-policy coverage, constraints remain business follow-ups. Recheck Chinese references if the PDF changes again.
