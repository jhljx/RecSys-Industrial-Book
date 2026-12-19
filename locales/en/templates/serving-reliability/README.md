---
lang: en
title: Serving Reliability Practice
permalink: /locales/en/templates/serving-reliability/
---
# Serving reliability practice

This deterministic teaching simulator explores capacity limits, dependency timeouts, fallback and tail latency. It uses simulated requests; production latency requires a real concurrent load test.

## Run and check

```bash
python3 templates/serving-reliability/app.py --requests 100 --capacity 80
python3 templates/serving-reliability/app.py --requests 100 --capacity 80 --dependency-latency-ms 100
```

Check `non_empty == requests`, fallback for excess capacity and dependency timeouts, and the reported P99 and fallback rate. Observe QPS, P50/P99, rejection and timeout rates, circuit state, fallback rate and non-empty response rate.

## Extended guidance

Try burst traffic, circuit recovery windows and multiple fallback levels. Production substitutions need real load generation, concurrent execution, dependency isolation, alerts, canary releases and rollback.

## Book evidence

Use [English Chapter 17, PDF pages 3–4](../../../../editions/en/ch17.pdf#page=3) for timeout budgets and [pages 5–6](../../../../editions/en/ch17.pdf#page=5) for stability governance. The simulator is a separate teaching implementation.

[All runnable projects](../README.md) · [Local Agent](../../../../knowledge-map/en/agent.html)
