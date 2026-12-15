# retrieval splits

- `dev_queries.csv` - 30 queries filed before 2024 for prompt tuning
- `test_queries.csv` - 100 queries filed from 2024 onward for evaluation
- `test_bm25_top20.csv` - frozen keyword-only rankings copied from `data/results/test/bm25_top20.csv`
- `dev_metrics.csv` - baseline hit rates at ranks 1, 5, and 20

each query comes from a different duplicate group and has an earlier known match. sampling uses seed 4650 and a january 1, 2024 utc cutoff.

use `dev_hybrid_top20.csv` or `test_hybrid_top20.csv` for both rerankers.
each query has 20 candidates in hybrid rank order. rerank the same 20 and save the new rankings separately.

match `query_id` and `candidate_id` to `issue_id` in `data/processed/reports.csv` to get the report text.

## held-out test setup

- frozen commit `1019bc1bdc4743035eafdaa5c9124dd5caefcb4f` contains both test csvs and the exact prompts, including retry instructions. direct uses `prompt` in `src/rerank_direct.py`. structured uses `prompt` and `ranking_prompt` in `src/rerank_structured.py`.
- use `gpt-4.1-mini-2025-04-14` through openai chat completions with temperature 0 for extraction and both scorers.
- join summary and description with a space, replace `[redacted]` with a space, strip the ends, and keep the first 6,000 characters per report. direct scores the two texts. structured scores the five extracted fields with source quotes or null.
- rank the same 20 candidates by integer score from 100 to 0. tied scores keep their original hybrid order. report hit@1, hit@5, and hit@20 across all 100 queries using duplicate group membership.
- verified 100 distinct test query groups with zero overlap with the 30 dev query groups. every test query has an older known duplicate in the corpus. all 2,000 candidate pairs have report text, strictly older candidates, and ranks 1 through 20 within each query.

local data fingerprints (sha256)

```text
cfe64e6b2a8e58ea45c7f31f88d7a9378088a1f1d81d1a0211d8e0707369784d  data/processed/reports.csv
c10188cd953c15d01055ed5af608a714af61aeca4442e666f7d9d9d1bdacb1a9  data/processed/groups.csv
```
