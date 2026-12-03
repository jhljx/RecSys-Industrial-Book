---
id: ecmm-entire-chain-domains
title: ECMM Entire-Chain Cross-Domain Modeling
chapter: 22
prerequisites: [cascade-selection-bias]
lang: en
---

## Definition
ECMM uses candidates across cascade stages, organizes downstream admission and final clicks as related tasks, and learns cross-domain information with multiple towers.

## Key judgment
Pre-ranking training should see more than exposures. Cross-domain objectives and routing must reflect stage distributions and observable-label boundaries.

## Engineering checks
Verify stage membership, task labels, and event containment. Report source-specific AUC, retention, and routing sparsity; avoid labeling unexposed items as observed nonclicks.

## Book evidence
English preview: `ch22.pdf`, PDF pages 3–4. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 3–5. [English PDF](../../../../editions/en/ch22.pdf#page=3); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=3).

## Extended guidance
Cross-domain benefits depend on full-cascade logging; chapter-generated logs are [MOCK].
