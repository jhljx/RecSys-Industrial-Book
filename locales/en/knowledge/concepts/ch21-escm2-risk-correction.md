---
id: ch21-escm2-risk-correction
title: ESCM² IPS and DR risk correction
chapter: 21
prerequisites: [ch21-esmm-product-supervision]
---

## Definition

Beyond joint CTR and CTCVR training, add click-propensity-weighted risk to CVR. The DR variant estimates risk by combining loss imputation over the entire space with weighted residuals on clicked samples.

## Core judgment

The DR imputation network predicts losses, not the true conversion labels of unclicked samples. Unbiasedness claims for IPS or DR depend on identification and estimation conditions; adding a counterfactual loss does not replace those conditions.

## Engineering checks

Check propensity calibration, extreme weights, and effective sample size by CTR bucket. Ablate IPS, the imputation term, and the residual term separately; monitor gradient variance and CVR calibration. Review training inputs and loss semantics for the propensity and imputation networks.

## Book evidence

English edition: `ch21.pdf`, PDF pages 8–12 (Section 21.1.3); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 7–12 (Section 21.1.3). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Weight clipping and cross-fitting can be engineering experiments, but report the bias and variance changes they introduce. Do not label them as unconditional guarantees of the original method.
