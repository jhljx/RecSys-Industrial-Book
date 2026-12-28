# Chapter 30: reinforcement learning for multi-task fusion

Ten independent paper implementations cover every deeply discussed method and all 24 numbered headings. Each module owns its model, training, inference/evaluation and detailed paper notes. [paper-coverage.json](paper-coverage.json) is the executable coverage contract. See [README.md](README.md) for the full input schema and method-specific deviations.

All default datasets are **[MOCK] synthetic teaching fixtures**. Successful runs establish the exercised algorithm paths, not original experimental results, production readiness or equivalence to authors' implementations. Each paper note lists the differences explicitly.

## Setup and execution

Python 3.10+, NumPy 1.24+, PyTorch 2.2+; CPU only, no downloaded datasets or external services.

```bash
python3 -m pip install -r requirements.txt
python3 -B batchrl_mtf.py --steps 30
python3 -B verify_all.py --report /tmp/ch30-verification.json
python3 -B -m unittest discover -s . -p 'test*.py'
```

## Paper modules

| Source | Section and algorithm | Detailed notes |
|---|---|---|
| batchrl_mtf.py | 30.3.1 BatchRL-MTF: Conditional action VAE, bounded BCQ perturbation, twin-Q training, PLE diagnostics and mixed exploration. | [BatchRL-MTF](batchrl_mtf.md) |
| rmtl.py | 30.3.2 RMTL: Session replay, pretrained two-task actor, negative-BCE task critics and dynamic supervised loss weights. | [RMTL](rmtl.md) |
| rlur.py | 30.3.3 RLUR: Activity policies, matured return normalization, separate retention critics and fixed-target RND exploration. | [RLUR](rlur.md) |
| tscac.py | 30.3.4 TSCAC: Two-stage auxiliary policies, independent critics, geometric-density projection and deterministic anchor optimization. | [TSCAC](tscac.md) |
| xmtf.py | 30.3.5 xMTF: State-conditioned monotonic fusion cells, low-dimensional outer RL and teacher-to-student ranking transfer. | [xMTF](xmtf.md) |
| paperec.py | 30.4.2 PAPERec: List-conditioned actor and objective networks, per-example gradient-norm rewards and sequential slate inference. | [PAPERec](paperec.md) |
| pantheon.py | 30.4.3 Pantheon: Frozen MMoE task embeddings, strict all-objective IPPO acceptance and training-only moment calibration. | [Pantheon](pantheon.md) |
| smorl.py | 30.5.1 SMORL: GRU recommendation with a supervised serving head and scalarized accuracy, diversity and novelty Q regularization. | [SMORL](smorl.md) |
| grade.py | 30.5.2 GRADE: LambdaLoss initialization, continuous Dirichlet exploration, grouped clipped policy updates and composite ranking rewards. | [GRADE](grade.md) |
| unex_rl.py | 30.6.1 UNEX-RL: Cascading observation reconstruction, global critic, explicit downstream gradient ablation and category-quantile rewards. | [UNEX-RL](unex_rl.md) |

Shared CLI: `--steps`, `--samples`, `--batch-size`, `--seed`, `--data`, `--test-data`, `--checkpoint`. Every module trains before evaluating a separate heldout set. Steps count iterations per phase, not total optimizer updates. The last stdout line is actual JSON with finite metrics, positive configured training steps and the measured L2 parameter change.

TSCAC supports `--actor-mode likelihood` and `--actor-mode deterministic`; UNEX-RL supports the explicit `--stop-gradient` ablation; SMORL supports predicted/default and logged reward actions. GRADE uses a continuous Dirichlet policy, default concentration period 50000; `--period 20` only shortens verification. The older categorical group example is auxiliary, not a GRADE implementation.

## Input protocol

Request NPZ has strict finite tensors: state/next_state [N,8], scores/labels/observed [N,12,4], items [N,12,8], history [N,5,8], action/feedback [N,4], done/session_end/mature/gap/activity/chosen [N]. Scores/actions are in (0,1), labels in [0,1]; masks are binary; activity and chosen are integers. Unexposed labels are never treated as observed negatives. Use explicit trajectory termination, not end-of-file inference. A single file splits at a true terminal boundary; separate train/test files require upstream user/time isolation.

RMTL additionally requires next_selected_item [N,8]; UNEX-RL requires next_scores [N,12,4], stage_actions [N,stages,4], stage_reward [N] and nonnegative integer cqr_category [N]. Successor context must be recorded, not inferred by rolling unrelated rows. The request preparer builds known successors but cannot invent multi-stage actions or rewards.

SMORL has a separate fixed-catalog schema: sequence/next_sequence [N,5], integer action/target [N], binary done [N], finite nonzero diversity_embedding [12,16] shared by train/test. PAPERec requires an observed slate of at least list_length candidates for both objective labels.

```bash
python3 -B prepare_data.py --mock --output /tmp/ch30-requests.npz
python3 -B prepare_data.py --input /path/requests.jsonl --output /path/new-requests.npz
python3 -B rmtl.py --data /path/train.npz --test-data /path/test.npz --steps 30
```

JSONL requires user_id, session_id, timestamp, explicit boolean terminated and request fields. Preprocessing rejects a nonterminal user tail with no successor and refuses existing output paths. Real task definitions, model versions and behavior-policy densities must match the selected paper. Synthetic task proxies are not business data.

## Auxiliary sources and validation

| File | Purpose |
|---|---|
| common.py | Strict request tensors, NPZ input, synthetic logs, target updates, NDCG and LambdaLoss. |
| prepare_data.py | Explicit-successor JSONL preprocessing that rejects censored tails and existing output files. |
| reward_mdp.py | Auxiliary foundations: reward scale, conserved credit, cross-session discounting and terminal masks. |
| multi_critic.py | Auxiliary foundations: independent tabular critics, scalarization and finite-policy projected dual constraints. |
| pareto_group.py | Auxiliary foundations: minimum-norm gradients, Dirichlet samples and categorical group-relative updates. |
| test_papers.py | Paper-specific mathematical, gradient, frozen-model, input-validation and boundary tests. |
| test_mechanisms.py | Foundation tests for termination, credit conservation, feasibility and common descent. |
| verify_all.py | Isolated normal and rejected paper runs, actual JSON validation and mathematical test suite. |

The verifier runs each manifest normal/boundary command in a temporary source copy and then the mathematical/gradient tests. It verifies current outputs, not stored success records. Timeouts are bounded. Per-paper notes separately explain algorithm correspondence, training order, formulas and deviations.

Checkpoints store configuration and model state_dict only. Restore the relevant source classes using that configuration; there is no standalone checkpoint-only inference CLI or complete training-resume guarantee.

Primary preprints were cross-checked when accessible. ACM full text for xMTF and PAPERec was unavailable during this task, so those implementations follow the book's detailed method sections and retain DOI references. Finite training does not guarantee KL feasibility, Pareto optimality, global monotonicity or policy improvement. No original experimental performance or production integration is claimed.

See [verification.md](verification.md) for the actual local run results: 13 normal branches, 10 rejected branches, 45 final-source tests and per-paper parameter changes. These use synthetic fixtures, not original experimental datasets.
