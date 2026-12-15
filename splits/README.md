# retrieval splits

- `dev_queries.csv` - 30 queries filed before 2024 for prompt tuning
- `test_queries.csv` - 100 queries filed from 2024 onward for evaluation
- `dev_metrics.csv` - baseline hit rates at ranks 1, 5, and 20

each query comes from a different duplicate group and has an earlier known match. sampling uses seed 4650 and a january 1, 2024 utc cutoff.

use `dev_hybrid_top20.csv` or `test_hybrid_top20.csv` for both rerankers.
each query has 20 candidates in hybrid rank order. rerank the same 20 and save the new rankings separately.

match `query_id` and `candidate_id` to `issue_id` in `data/processed/reports.csv` to get the report text.
