# Choosing a winner and rejecting both answers in Chatbot Arena

When two AI answers compete, what helps predict which one a voter selects? Do the same clues help predict when the voter rejects both? In 46,304 eligible comparisons, adding ten text features to models that already included answer length produced a small gain in predicting the winner and a larger gain in predicting dual rejection.

### The voting task

Arena voters compared two responses to the same request [1]. They could select A or B, record an ordinary tie, or mark both answers as bad. The June to August 2024 release contained 106,134 votes [2]. Of these, 48,105 were anonymous, single-turn comparisons labeled English that passed the structural checks. Requiring the publisher’s refusal flag to be false excluded 1,801 votes and left 46,304 pairs.

| Outcome | Votes | Share |
| --- | --- | --- |
| A won | 14,047 | 30.3% |
| B won | 14,497 | 31.3% |
| Ordinary tie | 8,916 | 19.3% |
| Both bad | 8,844 | 19.1% |

### Two outcomes, two models

The winner model used only decisive votes. It compared the answers by subtracting B’s feature values from A’s. The rejection model used every vote, comparing “both bad” with all three alternatives. It used the pair average and absolute difference for each feature, plus prompt length and the publisher’s coding label.

Both models included model identities and an intercept. Beyond log answer length, predictors covered headings, lists, uncertainty phrases, opening preambles, follow-up offers, examples, numbers, fenced code, prompt vocabulary overlap and repeated word pairs. Length used a count of English-style word and number tokens. Repetition measured the fraction of adjacent token pairs left over after counting each distinct pair once. A short answer with no such pairs received a score of zero.

### What this analysis adds

Prior Arena work examined how controlling for length and Markdown changes model rankings [3]. This analysis asks how much additional information text features carry for each voting decision. It also tests whether coding-related patterns depend on how a coding request is identified.

## How much did the text features help?

The analysis assigned judge identifiers to separate training and test groups. Training used 34,436 votes. Removing 683 test votes whose prompts also appeared in training after whitespace normalization left 11,185 test votes from 5,707 judge identifiers. The split prevents exact overlap on those two measures. Similar prompts and unstable identifiers could still cross groups.

### Predictive performance on held-out votes

| Outcome | Test votes | Length AUC | Full AUC | Log-loss reduction (95% CI) |
| --- | --- | --- | --- | --- |
| Winner | 6,966 | 0.6843 | 0.6876 | 0.00229 (0.00056 to 0.00418) |
| Both bad | 11,185 | 0.5935 | 0.6423 | 0.01044 (0.00654 to 0.01417) |

AUC measures how often a model ranks a randomly selected positive case above a negative case. The length model includes baseline controls. Positive log-loss reductions indicate better probability predictions. Intervals use 1,500 paired bootstrap samples of test judge identifiers, conditional on the fitted models.

The full model improved AUC by 0.0033 for winner selection and 0.0488 for rejection. The two tasks differ in their outcomes, samples and inputs. The size of that gap alone cannot establish that people find one judgment easier.

### Which features were associated with the vote?

The estimates below come from the training sample. They use refined markers and model-pair controls. The comparison excludes 4,467 prompts with ambiguous technical cues, leaving 18,419 decisive votes and 29,969 total votes.

| Feature / outcome | Prompt group | Odds ratio | Approx. 95% interval |
| --- | --- | --- | --- |
| Closing offer / win | No cue | 0.798 | 0.707 to 0.900 |
| Closing offer / win | Code cue | 0.617 | 0.466 to 0.817 |
| Example / both bad | No cue | 0.503 | 0.389 to 0.651 |
| Example / both bad | Code cue | 0.552 | 0.361 to 0.844 |
| Repetition / both bad | No cue | 1.388 | 1.317 to 1.462 |
| Repetition / both bad | Code cue | 1.152 | 1.034 to 1.282 |

Adjusted odds ratios with approximate 95% intervals. An odds ratio of 1 marks equal odds. Offers compare presence with absence in a competing answer. Examples compare both answers containing a marker with neither. Repetition measures a 10 percentage point increase in the pair average at a fixed gap.

## How much depends on the wording?

### Closing offers and coding requests

Answers with a closing phrase such as “let me know” had lower adjusted odds of winning in both groups. The marker had to start in the last quarter of the remaining text after removing fenced code. The prompt classifier looked for syntax, programming terms and action words. A prompt without a detected cue may still concern code. An offer can accompany unfinished work. The vote cannot tell us whether the wording itself mattered.

On identical rows, the ratio of coding to other offer odds ratios was 0.708 (95% interval 0.545 to 0.918) using the publisher label. With a prompt-only classifier it was 0.773 (0.573 to 1.043). The second interval includes equal associations. The evidence for a larger coding penalty is therefore sensitive to task definition. The two estimates were not formally tested against each other.

### Examples, repetition and rejection

When both answers used phrases such as “for example,” adjusted rejection odds were roughly half those for pairs with neither marker. The corresponding winner odds ratios were close to one, at 1.008 without a code cue and 0.974 with a cue. Higher repetition was associated with more dual rejection in both groups. Giving equal weight to each judge identifier preserved these directions.

A single AI reviewer inspected 132 selected excerpts with votes hidden. Invitations appeared in 22 of 24 offer-marker positives. Illustrations appeared in 19 of 20 example-marker positives and 13 of 20 selected negatives with alternative phrasing. In a separate 72-prompt review, 19 of 24 explicit coding cues were judged coding requests. The selected excerpts cannot establish population accuracy or agreement between reviewers.

### Limits of inference

The exploratory logistic regressions used L2 regularization (C = 1). Association models included shrunk model-pair effects and task interactions. Approximate intervals account for clustering by judge and prompt. The reported interaction intervals are unadjusted for multiple comparisons. The holdout assessed the earlier prediction models only. A prior pilot used this release. No external replication was completed.

Voters selected their own requests. Publisher labels can be imperfect. The study measured neither factual correctness nor task completion. These results describe votes in this sample and cannot show that editing a phrase would change a vote.

### References

[1. Chiang, W.-L., et al. (2024). Chatbot Arena. ICML, PMLR 235, 8359-8388.](https://proceedings.mlr.press/v235/chiang24b.html)

[2. LMArena. Arena Human Preference 100k. Tang, K., Chiang, W.-L., & Angelopoulos, A. N. (2025). Arena Explorer.](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-100k)

[3. LMSYS (2024). Does style matter? Disentangling style and substance in Chatbot Arena.](https://www.lmsys.org/blog/2024-08-28-style-control/)
