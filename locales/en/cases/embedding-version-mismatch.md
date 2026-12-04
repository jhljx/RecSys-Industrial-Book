---
lang: en
title: Model and Embedding Version Mismatch
---
# Model and embedding version mismatch

## Symptoms and anonymized evidence

After release, serving reports no errors, but vector retrieval quality and consumption metrics decline. Rolling back only the model does not fully recover them. The model has changed while the embedding cache still returns old values; cache keys omit the release version, and the ANN index and user tower belong to different artifact sets.

## Diagnosis and response

Independent artifact rollout creates a silent semantic mismatch. Introduce a release manifest, carry versions on requests, cache keys and indexes, reject incompatible switches and roll back the entire release.

## Verification

Inject incompatible versions and confirm the release gate rejects them. Compare retrieval metrics between the old and new releases during a canary. These are verification steps, not claims that an online experiment has run.

## Book evidence

[English Chapter 17, PDF pages 10–11](../../../editions/en/ch17.pdf#page=10) discusses embedding serving and related model-serving components.

## Extended guidance

This anonymized teaching case contains no private architecture or business data. The release-manifest response is an engineering exercise, not a quoted book procedure.

[English chapter reading map](../knowledge/chapters/ch17.md) · [Runnable projects](../templates/README.md)
