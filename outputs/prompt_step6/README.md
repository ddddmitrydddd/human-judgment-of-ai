# Step 6: Prompt-only task sensitivity and closure

The 2024 discovery sample is unchanged (34,436 rows). The new analysis substitutes a conservative lexical task proxy for the publisher's code label. It tests whether observed task moderation is sensitive to this operationalization. Strict analyses exclude 4,467 ambiguous technical cues, retaining 29,969 votes, 18,419 decisive; inclusive analyses group ambiguous cues with the residual. Same-row publisher-label comparison, vote-, judge- and prompt-weighted specifications, regularized pair controls and approximate two-way cluster intervals as in Step 4.

Reproduce from the root with the pinned 2024 file from Step 2:

```sh
python -m src.context_audit
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m src.prompt_step6
python -m src.summarize_prompt_step6
python src/plot_prompt_step6.py
python -m unittest discover -s tests
```

The first step regenerates Step 5 private review excerpts used for approximate exclusion from the new sample. Step 6 review labels were frozen for 72 prompt excerpts (24 per classifier category); the summary joins the regenerated private key. The single AI reviewer classified visible requests as code, noncode, or uncertain, without the individual classifier labels, outcomes or model identities displayed; aggregate results were already known. Labels are not independent human judgments, and the approximate excerpt-prefix exclusion does not establish perfect sample disjointness.

- Explicit code cue: 19 code, 3 noncode, 2 uncertain.
- No code cue: 23 noncode, 1 uncertain.
- Ambiguous technical: 2 code, 18 noncode, 4 uncertain.

These are enriched descriptive counts, not population precision or recall estimates.

## Main lesson
Closing offers were negatively associated with decisive preference in both strict cue strata, but moderation no longer clearly excluded OR=1 (interaction OR 0.773, 95% approximate CI 0.573–1.043), unlike the same-row publisher-label estimate 0.708 (0.545–0.918). Example-marker rejection moderation likewise weakened (1.097, 0.683–1.761); both strata retained a negative association. Average repetition retained a positive rejection association in both strata; the interaction estimate was 0.830 (0.738–0.932) under vote weighting, and 0.883 (0.774–1.008) under equal-judge weighting. Do not claim a stable code-versus-noncode psychological mechanism.

All 10 retained Step 6 fits reported convergence. Source SHA-256 was checked at closure; the 15 unit tests passed; see VERIFICATION.md at the repository root for the subsequent submission review. No independent 2025 feature-outcome test was completed.
