# Step 4: Discovery robustness and task interaction

Reproduce from repository root with pinned 2024 data (see Step 2):
```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m src.robustness_step4
python src/plot_robustness.py
python -m unittest discover -s tests
```
The SHA-256 matches Step 2. Same 34,436 discovery rows as Step 3; 21,283 decisive, 4,339 code-labeled. Reused discovery data only; 2025 not accessed, 2024 grouped test partition not analyzed here. No independent validation claims.

Ten models: two endpoints, five sensitivity specifications. Original markers with signed identity controls (decisive) or symmetric identity controls (rejection); exact unordered model-pair controls replace identity indicators (signed for decisive, symmetric for rejection); then refined markers with pair controls, vote weighting, equal observed judge hash weighting, and equal normalized prompt group weighting. All L2-regularized C=1; pair effects are shrunk, not unpenalized exact fixed effects. Interactions with publisher code flag for focal contrasts. Other features and length retained. Rejection adds prompt length, code flag and a broad prompt example-word indicator. No causal interpretation. Group weights independently normalized within endpoint.

Refined features remove triple-backtick fenced blocks, not all code, then detect offer markers whose match starts in final 25% of remaining characters; other offer indicates marker outside this region with no terminal match. Example marker and repeated lexical bigram share recomputed outside fences. A marker is not necessarily a genuine request/offer/example. See Step 6 for prompt-only classification. Earlier-offer support sparse.

Approximate two-way cluster-robust ridge-logistic Wald intervals (judge hash, exact prompt hash, subtract intersection), using influence calculation via sparse penalized Hessian; no finite-sample corrections. Interaction OR is ratio of stratum ORs; p-values unadjusted across exploratory tests/specifications; do not treat as confirmatory. Comparison of separate outcome estimands cannot identify preference mechanisms. Both-present vs neither comparisons are conditional on gap zero; repeated-bigram mean OR is per 10 percentage points at fixed gap. Full results, sample support and convergence flags in results.json. All ten fits converged.
