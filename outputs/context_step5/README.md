# Step 5: Preliminary contextual measurement audit

## Design
The pinned 2024 dataset hash is checked. Same discovery split as Step 3, no 2024 test partition or 2025 content analyzed. One randomly selected response per eligible evaluation, then deterministic seed 5721 samples distinct normalized prompts across the entire audit. Two tasks: closing offer (72) and example (60). For each task and publisher code flag: marker-positive, marker-negative with alternative lexical cue, and marker-negative without alternative cue. Twelve or ten per stratum. These are balanced enriched samples, not representative prevalence samples.

```sh
python -m src.context_audit
python -m src.summarize_context
python -m unittest discover -s tests
```

First command regenerates text excerpts and stratum keys in private ignored data/raw/context_step5. No raw conversations or persistent identifiers shipped. annotations.json contains review-local sequential IDs and frozen categorical decisions; it can be joined to regenerated private sample by ID. The summary/plot use annotations only. Review protocol was exploratory, not preregistered. The reviewer saw truncated prompt excerpts first without responses; task judgments were recorded before inspecting responses. Response excerpts were then reviewed separately without outcome, model identity, publisher code flag, or sampling stratum. The reviewer knew the research leads and lexical definitions. The excerpts selected around markers or alternative phrases can reveal group membership indirectly. AI single-reviewer coding is not independent human annotation or verified truth. No interrater reliability is available.

## Coding rubric
- Prompt task: code if explicitly needs writing, modifying, debugging, explaining code or commands; noncode if no such requirement; uncertain for truncated/ambiguous software configuration, technical tasks or unclear deliverable. The review is narrower than publisher's label.
- Closing offer: visible assistant-directed invitation to continue (generic or specific), deferral of requested work, or none visible. Third-party advice, authored email/dialogue, and conditional instructions to the user are excluded. Suffixes up to 630 characters after code-fence removal; reviewer inspected displayed suffixes, including earlier portions of longer excerpts when checking none labels.
- Example: visible concrete illustration, scenario, named instances or sample demonstrating a more general point; not visible if the excerpt did not contain one; uncertain if code removed or insufficient context. Directly requested factual lists and creative artifacts are generally not examples by themselves. Review used excerpts up to 790 characters, some output clipped to 650 in the review view. Marker and alternate-phrase contexts are disproportionately visible by design. No assessment of example correctness or quality.
- Labels are categorical judgments of visible text only, not claims about human psychology. Rubric was refined during review; do not interpret as confirmatory.

## Results
- Offers: positive 22/24 (13 generic, 7 specific, 2 deferred, 2 none). Negative strata 0/24 each. Approximate descriptive Wilson intervals in summary; balance and prompt sampling invalidate population claims.
- Examples: positive 19/20; alternate-phrase negatives 13/20 visible, one uncertain; other negatives 3/20 visible, four uncertain. Counts of visible target, not full-answer recall.
- Prompt-only coding review: publisher code 39 clear coding, 14 noncode, 13 uncertain; publisher noncode 1 clear coding, 62 noncode, 3 uncertain. Neither classification is established ground truth.
- No new preference-outcome testing in this step. See Step 6 for the subsequent task sensitivity analysis.
