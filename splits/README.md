# retrieval splits

- `dev_queries.csv` - 30 queries for prompt tuning
- `test_queries.csv` - 100 queries for evaluation

the two sets share no duplicate groups.

use `dev_hybrid_top20.csv` or `test_hybrid_top20.csv` for both rerankers.
each query has 20 candidates in hybrid rank order. rerank the same 20 and save the new rankings separately.

match `query_id` and `candidate_id` to `issue_id` in `data/processed/reports.csv` to get the report text.
