# duplibug
rag based github issue duplicate detection

cs4650

```mermaid
flowchart TD
    data["firefox reports from gitbugs"] --> corpus["clean text and index reports"]
    corpus --> search["search reports older than the query"]
    query["new bug report"] --> search
    search --> bm25["bm25 keyword search"]
    search --> dense["embedding search"]
    bm25 --> hybrid["fuse rankings and keep the top 20"]
    dense --> hybrid
    hybrid --> direct["direct llm reranking"]
    hybrid --> evidence["extract fields and source quotes"]
    evidence --> structured["rerank by comparing evidence"]
    structured --> demo["streamlit shows the top 5 with excerpts"]
    bm25 -.-> eval["evaluate against known duplicate groups"]
    hybrid -.-> eval
    direct -.-> eval
    structured -.-> eval
```

---
streamlit demo

- install with `python3 -m pip install -r requirements.txt`, then run `python3 -m streamlit run app.py` from the project root
- saved examples include the top five results, annotated differences, and source excerpts for two firefox reports. they open offline
- for a new report, run the etl once and set `OPENAI_API_KEY` in `.env`. the first search loads the embedding model and builds the local index if needed
- live search compares the hybrid top 20, then shows the five highest structured scores. explanations use the extracted fields locally. expand a result to compare the original wording
- `python3 -m src.benchmark_demo bookmarks` - time a first live submission and five cached repeats. also accepts `pdf` and `tabs`. uses the local embedding model, an empty temporary api cache, and real api calls. timings are saved in `data/results/latency/`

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

structured evidence extraction

- `python3 src/rerank_structured.py --query_id 1844982` - extract evidence for one dev query and its 20 candidates
- `data/results/structured/dev_1844982_evidence.json` - five fields per report, with source quotes or null
- `python3 src/rerank_structured.py --query_id 1844982 --rerank` - score the same 20 candidates using their saved evidence
- `data/results/structured/dev_1844982_structured_top20.csv` - candidates ranked by duplicate score (0 to 100). ties keep hybrid order
- `python3 src/rerank_structured.py --dev` - extract and rank all 30 dev queries. reuses cached evidence and scores
- `data/results/structured/dev_structured_top20.csv` - structured rankings for all 600 dev pairs
- `data/results/structured/dev_comparison.csv` - hybrid, direct, and structured hit rates. run the full direct reranker first

held-out test run

- `python3 src/rerank_direct.py --split test --workers 8` - score all 2,000 test pairs from the report text
- `python3 src/rerank_structured.py --split test` - extract evidence and score the same pairs
- `data/results/direct/test_direct_top20.csv` and `data/results/structured/test_structured_top20.csv` - final rankings for the 100 test queries
- `python3 src/evaluate.py --split test --compare-only` - rebuild the four-method comparison from saved rankings. hit@5 is the primary metric

---
richard xu, xingjian ren
