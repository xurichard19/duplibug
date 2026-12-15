# duplibug
rag based github issue duplicate detection

cs4650

---
download and process firefox data
> python3 src/etl.py

- `data/processed/duplicates.csv` - pairs of duplicate issue ids
- `data/processed/groups.csv` - group id for each linked issue
- `data/processed/reports.csv` - issue id, summary, description, and creation time

direct llm reranking

- set `OPENAI_API_KEY` in a local `.env` file or the shell
- defaults to `gpt-4.1-mini-2025-04-14`. set `OPENAI_BASE_URL` and `OPENAI_MODEL` for another compatible provider
- one dev query: `python3 src/rerank_direct.py --query_id 1844982`
- full dev set: `python3 src/rerank_direct.py`
- rankings, metrics, and cached scores are in `data/results/direct/`. rerunning reuses completed pairs

---
richard xu, xingjian ren
