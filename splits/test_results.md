# held-out results

100 firefox queries. the primary metric is hit@5. a hit means at least one older report from the query's duplicate group appears in the top k. bm25 uses its own keyword top 20. hybrid, direct, and structured share the hybrid top 20.

| method | hit@1 | hit@5 | hit@20 |
| --- | ---: | ---: | ---: |
| bm25 | 30/100 | 42/100 | 51/100 |
| hybrid | 35/100 | 54/100 | 75/100 |
| direct | 59/100 | 72/100 | 75/100 |
| structured | 62/100 | 73/100 | 75/100 |

hybrid found a top-five match for 12 more queries than bm25. reranking the hybrid candidates added 18 top-five hits with direct scoring and 19 with structured scoring, on net.

at rank 1, direct gained 26 hits and lost 2 relative to hybrid. structured gained 28 and lost 1. compared with direct, structured gained 5 hits and lost 2 at rank 1, and gained 2 and lost 1 at rank 5. the hybrid pool contained no known duplicate for 25 queries.

## line-1 citation repairs

two reports each occupy one source line. their extraction response schema required each cited span to start and end at line 1. both used the frozen model, prompts, and ranking rule.

- query `1893311`, candidate `1893076` — scored 65 and ranked second. the pool contains no known duplicate, so adding this score changed no hit count.
- query `1936309`, candidate `1935952` — scored 75 and ranked first. it is the only known duplicate in the pool. including it added one hit at ranks 1, 5, and 20 compared with omitting that candidate.

the other 1,998 structured scores matched the saved partial run. an offline replay reproduced both final ranking files. `data/results/structured/test_comparison.csv` contains the hit rates and `test_duplicate_ranks.csv` contains the best known duplicate rank per query and method.

## examples from completed queries

- `1939197` — the query describes an expanded group that will not collapse. structured ranked a linked tab-group report first. direct picked a bookmark expand/collapse report.
- `1889391` — the query describes losing tabs after closing a normal window while a private window is open. direct ranked a linked report with this window sequence first. structured picked a report about losing pinned tabs.
