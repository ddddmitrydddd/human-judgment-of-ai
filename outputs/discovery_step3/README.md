# Step 3: Exploratory feature-outcome analysis

Run from repository root after downloading 2024 source using the pinned instructions in the Step 2 audit.

```sh
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m src.discover_features
python src/plot_discovery.py
python -m unittest discover -s tests
```

## Scope and results
- Source: 106,134 votes, 46,304 validated anonymous English single-turn pairs with publisher non-refusal flag. All four vote outcomes retained initially. Exclusions limit generalizability; language/refusal/code flags are publisher classifications.
- Split: 34,436 train; 11,868 candidate test, 683 removed due to exact whitespace-normalized prompt match in training, 11,185 remaining; no overlap in judge hash or normalized prompts. Near duplicates and user-hash instability remain possible. The 2024 corpus was previously used for a length pilot; this is not fully untouched external validation.
- Decisive fit 21,283 train / 6,966 test; outcome A vs B. Signed response-feature differences, model identity and fitted position intercept.
- Rejection fit 34,436 train / 11,185 test; both bad vs all other outcomes. Symmetric mean and absolute gaps of response features plus model identities, publisher code flag and prompt length. Ties retained as other outcomes.
- Features: regex presence, not semantic class; word-token length counts ASCII letter/numeric tokens, not provider tokenizer counts. Prompt coverage scaled in ten-percentage-point increments of non-stopword prompt vocabulary matched by answer; repetition is repeated adjacent word-token bigram fraction in ten-point units, includes code. No actual correctness, quality, confidence or task-appropriateness measure.
- Model comparison: regularized logistic regression, C=1. Model-only (rejection baseline also prompt length and code), add response length, add remaining features. Test metrics and paired judge-bootstrap intervals (1,500 repetitions) evaluate predictive improvement, not population representativeness; residual prompt clustering may affect uncertainty. Full-model exploratory coefficients use approximate ridge-logit two-way cluster sandwich (judge, prompt, subtract intersection), no finite-group correction; approximate Wald intervals and BH adjustment within each outcome model. These are discovery estimates, not confirmatory significance. No test-set coefficient tuning performed. Rejection's two terms for each feature mean and gap permit both-present vs neither interpretation at gap zero. For raw marker win rates, only training decisive pairs with discordant binary markers enter.
