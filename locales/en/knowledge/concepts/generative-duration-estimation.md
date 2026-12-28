---
id: generative-duration-estimation
title: Generative Watch-Time Prediction
chapter: 23
prerequisites: [duration-modeling]
lang: en
---

## Definition
Generate watch time conditionally, using discrete duration sequences or continuous latent-variable generation to represent feedback given users and videos.

## Key judgment
GR generates duration tokens autoregressively; FlowTime uses continuous VAE generation and flow-based personalized priors. Their shared paradigm is generative prediction.

## Engineering checks
Fix inputs, training samples, and serving budgets. Compare cohort gains, objective trade-offs, training-serving consistency, and inference cost.

## Book evidence
English preview: `ch23.pdf`, PDF pages 28–32. [English PDF](../../../../editions/en/ch23.pdf#page=28).

Corresponding sections: 23.5.1, 23.5.2.

## Extended guidance
This grouping explains a common problem and decision; it does not imply identical architectures or experimental results.
