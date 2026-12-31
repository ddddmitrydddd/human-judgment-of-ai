# Submission review · 30 December 2026

The paper and this record supersede checkpoint notes. The review used Python 3.12.16 and the exact six versions in requirements.txt. The numerical modules ran in a separate working copy using a fresh download of the 2024 input. Dependencies were already installed. The new reproduce.py driver combines the individual steps for future use. The review ran the modules directly.

- Verified the original archive manifest and the 380,088,205-byte Parquet file against the archived SHA-256 digest. The source had 106,134 unique vote IDs. The 2024 audit JSON matched exactly.
- All 15 unit tests passed. A second implementation reconstructed the partition using full normalized prompt strings. Training contained 21,283 decisive votes, 6,695 ordinary ties and 6,458 dual rejections. The corresponding test counts were 6,966, 2,044 and 2,175.
- The vectorizer learns its vocabulary on training rows. Both the judge-hash and normalized-prompt disjointness assertions passed. The test set can include familiar AI models. A previous pilot examined the same release, and the prediction metrics do not validate later task interactions.
- The Step 3 results matched at reported precision. The largest absolute numeric discrepancy was below 5e-15. The paired bootstrap resamples test judge IDs and does not refit the model.
- The Step 5 sample key agreed with all 132 annotation records on selection fields. The review summary reproduced using frozen judgments.

- All ten Step 4 fits and all ten Step 6 fits converged. Both complete result files matched exactly. The regenerated 72-prompt sample key and frozen labels reproduced the archived Step 6 summary.

## Scope

This is computational reproduction of an exploratory analysis by the same project workflow. Independent human review, a separate replication dataset and an independent correctness measure remain unavailable. The 2025 audit and earlier pilot are historical supporting materials and were outside the rerun. Model and task controls cannot account for all content differences. No raw prompts, individual votes or persistent participant identifiers are included.
