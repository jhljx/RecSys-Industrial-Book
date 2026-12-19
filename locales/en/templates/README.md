---
lang: en
title: Runnable Recommendation-System Projects
permalink: /locales/en/templates/
---
# Runnable recommendation-system projects

Four projects use small synthetic datasets and `[MOCK]` dependencies for local practice. Run commands from the repository root.

| Project | Main path | Failure path | Check |
|---|---|---|---|
| Request pipeline | `python3 templates/recommendation-pipeline/app.py --user u1 --limit 5` | Add `--simulate-overload` | Ranked IDs, degradation state and stage latency; overload uses hot-item fallback. |
| Vector release contract | `python3 templates/two-tower-ann/app.py --user u1 --limit 3` | Add `--inject-version-mismatch` | Incompatible model/index or request/index versions reject the request with exit code 2. |
| Feature time consistency | `python3 templates/feature-consistency/app.py` | Add `--inject-leakage` | Every feature time is no later than its label time; leakage rejects output with exit code 2. |
| [Serving reliability](serving-reliability/README.md) | `python3 templates/serving-reliability/app.py --requests 100 --capacity 80` | Add `--dependency-latency-ms 100` | Non-empty responses, timeout/overload fallback, P99 and fallback rate. |

The vector project ranks four fixed item vectors exactly by cosine similarity. It does not train a two-tower model, implement an ANN index or demonstrate atomic rollout. The pipeline uses a monotonic request budget and does not start another stage after the deadline.

## Verify locally

```bash
python3 -m unittest discover -s tools/tests -p test_template_cli.py -v
```

These tests cover the four CLI normal and failure paths. Read the [English code explorer](../../../knowledge-map/en/code.html) for chapter-level algorithm examples.

## Book evidence

[English Chapter 18, PDF page 1](../../../editions/en/ch18.pdf#page=1) distinguishes exhaustive search from approximate retrieval. [English Chapter 17, PDF pages 3–4](../../../editions/en/ch17.pdf#page=3) provides request timeout context. Verify specific claims in the PDFs; the exercises are separate implementations.

## Extended guidance

For production, replace mocks with bounded RPCs and concurrency, versioned features and embeddings, circuit breaking, isolation, traces and metrics, staged release and rollback, and capacity testing at the target P99. Feature pipelines additionally need watermarks, late-data handling, backfill versions, snapshot audits and offline/online reconciliation. Vector systems additionally need training, export, ANN benchmarks and rollout validation.
