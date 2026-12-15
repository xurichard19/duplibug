"""time a live Streamlit submission and its cached repeats"""
import argparse
from collections import Counter
from contextlib import ExitStack
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

from . import demo, retrieve

cases = {
    "bookmarks": ("Right-clicking a bookmark folder opens no tabs",
                  "On Windows, I right-click a folder on the bookmarks toolbar and choose Open All Bookmarks. Nothing opens."),
    "pdf": ("Select All in a PDF highlights the tools menu",
            "I open a PDF, right-click the page, choose Select All, then open the Tools menu. The menu items are highlighted."),
    "tabs": ("Closing my regular window loses its tabs",
             "With a private window still open, I close my regular Firefox window. When I reopen it, my previous tabs are gone."),
}


def benchmark(case):
    title, description = cases[case]
    app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=900).run()
    app.radio[0].set_value("New report").run()
    app.text_input[0].input(title)
    app.text_area[0].input(description)
    rows = []
    totals = Counter()

    def timed(fn, name):
        def call(*args, **kwargs):
            start = perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                totals[name] += perf_counter() - start
        return call

    post = requests.Session.post

    def count_post(*args, **kwargs):
        totals["api_calls"] += 1
        return post(*args, **kwargs)

    # keep the real report index, give this query empty evidence and score caches
    with TemporaryDirectory() as cache, ExitStack() as stack:
        stack.enter_context(patch.object(demo, "cache_dir", Path(cache)))
        stack.enter_context(patch.object(requests.Session, "post", count_post))
        for obj, attr, name in [(retrieve, "load_reports", "load_index_s"),
                                (retrieve.Retriever, "__init__", "load_index_s"),
                                (retrieve.Retriever, "search_text", "retrieval_s"),
                                (demo, "extract", "extraction_s"), (demo, "score_pair", "rerank_s")]:
            stack.enter_context(patch.object(obj, attr, timed(getattr(obj, attr), name)))

        for run in range(6):
            totals.clear()
            app.button[0].click()
            start = perf_counter()
            app.run()
            elapsed = perf_counter() - start
            if app.exception or app.error:
                raise RuntimeError([e.value for e in [*app.exception, *app.error]])
            matches = app.session_state["result"]["matches"]
            assert len(matches) == 5
            if run == 0:
                first = matches
            elif matches != first:
                raise ValueError("cached results changed")
            stages = {k: totals[k] for k in ("load_index_s", "retrieval_s", "extraction_s", "rerank_s")}
            row = {"case": case, "run": run, "cache": "repeat" if run else "first",
                   **stages, "other_s": elapsed - sum(stages.values()), "total_s": elapsed,
                   "api_calls": totals["api_calls"]}
            rows.append(row)
            print(f"{case} run {run}: {elapsed:.3f}s, {row['api_calls']} API calls", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=cases)
    case = parser.parse_args().case
    # use the local embedding model for the benchmark
    os.environ["HF_HUB_OFFLINE"] = "1"
    result = benchmark(case)
    output = Path("data/results/latency")
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / f"{case}.csv", index=False)
