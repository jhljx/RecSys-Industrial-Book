---
lang: en
title: Tail-Latency Regression in Multi-Channel Retrieval
---
# Tail-latency regression in multi-channel retrieval

## Symptoms and anonymized evidence

Retrieval P99 rises for only some requests and leaves too few candidates downstream, while average latency changes little. One retrieval RPC develops a long tail. The total request timeout stays fixed, but child calls have no shorter deadline; after a timeout, execution still waits for other calls in the batch. Fallback supply is sufficient.

## Diagnosis and response

The slow dependency consumes the request budget without adequate isolation. Give its channel an independent deadline and concurrency cap, continue with other channels when it times out, and preserve a non-empty fallback.

## Verification

Inject a slow channel and measure end-to-end P99, channel timeout rate, candidate count and non-empty response rate. Use [the serving reliability exercise](../templates/serving-reliability/README.md) to explore simulated timeout and capacity conditions.

## Book evidence

[English Chapter 17, PDF pages 3–4](../../../editions/en/ch17.pdf#page=3) discusses timeout budgets; [pages 5–6](../../../editions/en/ch17.pdf#page=5) covers serving stability.

## Extended guidance

This anonymized teaching case does not describe a specific company's incident. Business thresholds require actual load and telemetry.
