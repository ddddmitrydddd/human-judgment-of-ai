# Choosing a winner and rejecting both answers in Chatbot Arena

[Read the paper](Human_Judgment_of_AI.pdf) · [Verification record](VERIFICATION.md) · [Editable manuscript](Human_Judgment_of_AI.md)

This exploratory analysis uses the June to August 2024 Arena Human Preference 100k release. It separates selection of a winner from rejection of both answers. The 2025 release appears only in historical audit materials. The proposed 2023 gated source was never analyzed.

## Reproduce the numerical analysis

Use Python 3.12 on Linux or macOS with symbolic link support. Review the [dataset terms](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-100k). Keep raw conversations and regenerated excerpts private. From the repository root run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw
curl --fail --location 'https://huggingface.co/datasets/lmarena-ai/arena-human-preference-100k/resolve/72e85b3ddc9c81bf7b659d6b03d4126dfd8fb34a/data/arena-explorer-preference-100k.parquet' -o data/raw/pilot.parquet
python reproduce.py
```

The script checks the source digest and runs the 2024 analysis in temporary storage. It compares six regenerated JSON files against the archived results. It reuses the saved annotations. The statistical code cannot recreate judgments about excerpts. For optional PDF rendering, install ReportLab 4.4.10 and run `python build_paper.py`. The plot reads Step 6 results. Text and table values are typeset constants for this edition.

## Reading the evidence

- Step 2 documents source files and descriptive checks. The standalone historical two-year audit requires seven extra shards. They are unnecessary for the paper.
- Step 3 contains the predictive comparison, outcome counts and holdout design.
- Steps 4 and 6 use only the training partition. Step 6 contains the final prompt-only estimates. The stored label “noncode” means no detected code cue in the strict prompt models.
- Step 5 and the Step 6 review files contain selected excerpt annotations. Their sampling fractions do not represent the voting population.
- The manuscript uses tables for the two PDF figures. The PDF layout is maintained separately in build_paper.py.

Source credits and links appear on page 3. No raw conversations or judge identifiers are distributed.

To check the training and test counts directly from the downloaded votes with a separate implementation, run `python check_counts.py`. It reconstructs the judge split from sorted identifiers and stores normalized prompts only in memory.
