# ch33 Exploration and Exploitation — Code Examples

[MOCK] Synthetic clicks and requests only. Run from code/ using Python 3.10+ and NumPy.

## Directory structure

```text
code/
├── ch01_bandits/
│   └── bandits.py    Compare epsilon-greedy, UCB1 and posterior sampling by cumulative regret
├── ch02_contextual/
│   └── contextual.py    Train shared LinUCB and evaluate a frozen policy with IPS, SNIPS and effective sample size
├── ch03_two_stage/
│   ├── two_stage.py    Compare CE and one- and two-stage IPS with a fixed ranker
│   └── README.md    Ma et al. (2020)
├── ch04_pipeline/
│   └── pipeline.py    Trace an exploration channel through quotas, bonuses, blending and budget fallback
└── verify_all.py    Check exposure accounting, IPS support, sampled gradients and budget fallback
```

## Quick start

```bash
python3 -m pip install numpy
python3 ch01_bandits/bandits.py
python3 ch02_contextual/contextual.py
python3 ch03_two_stage/two_stage.py
python3 ch04_pipeline/pipeline.py
python3 verify_all.py
```

## Chapter mapping

- 33.1–4: compare policies on a shared reward table. Only the displayed arm is updated.
- 33.5.1–2: compare estimates with known expected reward on held-out contexts. Logging probabilities are not LinUCB scores.
- 33.5.3: see [the training protocol](ch03_two_stage/README.md). Inspect expected display CTR, not raw loss across objectives.
- 33.6: trace a reserved slot after filtering; only actual displays consume the budget. This is not a long-horizon RL simulator.
