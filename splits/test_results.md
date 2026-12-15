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

## live demo latency

three synthetic reports covered bookmarks, pdf selection, and restoring tabs. each ran in a fresh python process with an empty evidence and score cache, followed by five resubmissions in the same session. the embedding model and corpus vectors were already on disk. streamlit's app test measured form submission through the completed server-side rerun. browser rendering, client network latency, initial page load, and model downloads are outside the measurement.

mean wall time per submission (3 first searches and 15 cached repeats)

| stage | first search | cached repeat |
| --- | ---: | ---: |
| load reports and index | 3.341 s | 0.000 s |
| retrieve 20 candidates | 3.675 s | 0.039 s |
| extract evidence | 73.041 s | 0.001 s |
| score 20 pairs | 21.237 s | 0.001 s |
| other app work | 0.102 s | 0.022 s |
| full submission | 101.396 s | 0.062 s |

first searches took 98.7–103.7 seconds, including 43–47 api calls each. extraction accounted for 72% of first-search time. cached repeats took 34 ms at the median (range 32–234 ms). all 15 returned the same five candidates, scores, and excerpts as their first search, with zero api calls.

the bookmark and pdf timings are from the original run. the tab timings in the table are from a fresh run after fixing reuse of single-line evidence. before the fix, the five tab repeats retried the api three times each and took 9.70 s at the median. after the fix they took 39 ms at the median. both runs are in the csv.

measured on apple silicon with python 3.12.7, streamlit 1.68.0, and `gpt-4.1-mini-2025-04-14`. [per-run timings](demo_latency.csv)
