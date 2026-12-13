---
id: ch21-snr-routing
title: SNR sparse subnetwork routing
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

Split shared layers into parallel subnetworks and learn connections that determine parameter-sharing scope. Hard Concrete relaxation and an expected L0 penalty jointly learn a sparse structure.

## Core judgment

Whether fewer connections reduce deployment cost depends on whether each connection contains an independent transformation matrix. SNR-Trans can remove connection matrices; SNR-Aver often needs an entire subnetwork to lose its effective connections before substantial savings occur.

## Engineering checks

For Trans and Aver separately, record effective connections, prunable parameters, per-task metrics, and actual inference time. Compare outputs after converting sampled training routes into a deterministic inference graph; check disconnected tasks and excessively strong sparsity penalties.

## Book evidence

English edition: `ch21.pdf`, PDF pages 2–5 (Section 21.1.1); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 2–5 (Section 21.1.1). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Pruning thresholds, sparse-operator support, and serving budgets depend on the actual runtime. Structural sparsity does not imply automatic hardware acceleration.
