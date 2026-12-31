# Step 2: Data audit and aggregation sensitivity

## Reproduce
Use Python 3.11+ and the pinned requirements at repository root. Obtain the official files under the publisher's terms; raw text is not redistributed. The designated 2023 dataset remains gated and was not analyzed.

```bash
pip install -r requirements.txt
mkdir -p data/raw/arena2025
curl -L --fail 'https://huggingface.co/datasets/lmarena-ai/arena-human-preference-100k/resolve/72e85b3ddc9c81bf7b659d6b03d4126dfd8fb34a/data/arena-explorer-preference-100k.parquet' -o data/raw/pilot.parquet
for i in $(seq 0 6); do
  f=$(printf 'train-%05d-of-00007.parquet' "$i")
  curl -L --fail "https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k/resolve/6322995ab34d7c2693e3f47dd13fa5caa0789a74/data/$f" -o "data/raw/arena2025/$f"
done
python src/audit_datasets.py
python src/audit_weighting.py
python src/plot_audit.py
python -m unittest discover -s tests
```

The JSONs include file SHA-256 values, schemas, aggregate counts and weighting sensitivity. Compare hashes before relying on reproduction.

## Audit findings
- 2024: 106,134 unique votes; 49,382 judge hashes. 73,295 votes belong to hashes with multiple votes. Of 88,651 matched nonempty single-turn prompt pairs, 23,327 belong to repeated whitespace-normalized prompt groups; the largest group has 692 rows.
- 2025: 135,634 unique vote IDs; 115,372 session IDs. 9,641 multirow sessions are observed contiguous from order 1, yielding 13,233 adjacent pairs; 6,221 have English language labels at both records (4,545 sessions). This is not proof of complete sessions. 15 duplicate session-order rows, 7,068 sessions missing order 1, 2,427 with internal gaps, 8 timestamp reversals in ordered records. These categories can overlap.
- Equal judge-hash weighting changes the 2024 both-bad share from 19.07% to 16.89%; equal session weighting changes the 2025 share from 11.62% to 11.64%. Different group definitions; neither weighting identifies population preference. Bootstrap intervals condition on observed grouping and approximate group independence. Repeated hashes are not verified people.
- Published 2025 interface changes around May 27: date is only a proxy, not recorded interface exposure. The release's sequential designs route decisive and tied evaluations differently; later evaluations are selected and cannot identify causal effects of earlier votes. Metadata token counts describe histories, not necessarily just the focal answer.
