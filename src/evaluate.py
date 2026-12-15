import argparse
from pathlib import Path
from time import perf_counter
import pandas as pd

if __package__:
    from .retrieve import load_reports, Retriever, run_batch
else:
    from retrieve import load_reports, Retriever, run_batch


def split_queries(reports, groups):
    # each query needs an older report in its group
    linked = reports.join(groups, on="issue_id", how="inner")
    first = linked.groupby("group_id")["created_at"].transform("min")
    eligible = linked[linked["created_at"] > first]
    cutoff = pd.Timestamp("2024-01-01", tz="UTC")

    def sample_groups(pool, count):
        group_ids = pool["group_id"].drop_duplicates().sample(n=count, random_state=4650)
        selected = pool[pool["group_id"].isin(group_ids)]
        return selected.groupby("group_id").sample(n=1, random_state=4650)

    dev = sample_groups(eligible[eligible["created_at"] < cutoff], 30)
    later = eligible[eligible["created_at"] >= cutoff]
    test = sample_groups(later[~later["group_id"].isin(dev["group_id"])], 100)
    columns = {"issue_id": "query_id", "group_id": "group_id"}
    return {name: rows[list(columns)].rename(columns=columns)
            for name, rows in [("dev", dev), ("test", test)]}


def evaluate(path, queries, times, groups):
    results = pd.read_csv(path)
    q = results["query_id"]
    c = results["candidate_id"]
    assert set(q) == set(queries)
    assert (c.map(times) < q.map(times)).all()
    assert not results.duplicated(["query_id", "candidate_id"]).any()
    assert (results["rank"] == results.groupby("query_id").cumcount() + 1).all()
    expected = {i: min(20, (times < times[i]).sum()) for i in queries}
    assert results.groupby("query_id").size().to_dict() == expected

    hits = results[q.map(groups) == c.map(groups)]
    best = hits.groupby("query_id")["rank"].min().reindex(queries)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    split = parser.parse_args().split
    reports = load_reports()
    groups = pd.read_csv("data/processed/groups.csv").set_index("issue_id")["group_id"]
    splits = split_queries(reports, groups)
    for name, rows in splits.items():
        path = Path(f"data/processed/{name}_queries.csv")
        rows.to_csv(path, index=False)

    queries = splits[split]["query_id"].tolist()
    output = Path("data/results")
    if split == "test":
        output = output / "test"
    retriever = Retriever(reports)
    start = perf_counter()
    run_batch(retriever, queries, output)
    print(f"retrieval and csv output: {(perf_counter() - start) / len(queries):.3f} s/query")

    times = reports.set_index("issue_id")["created_at"]
    ranks = splits[split].copy()
    metrics = []
    for name in ["bm25", "dense", "hybrid"]:
        best = evaluate(output / f"{name}_top20.csv", queries, times, groups)
        ranks[name + "_rank"] = ranks["query_id"].map(best).astype("Int64")
        rates = {f"Hit@{k}": (best <= k).mean() for k in [1, 5, 20]}
        metrics.append({"method": name, "queries": len(queries), **rates})

    summary = pd.DataFrame(metrics)
    print(summary.to_string(index=False, float_format="{:.1%}".format))
    summary.to_csv(output / f"{split}_metrics.csv", index=False)
    ranks.to_csv(output / f"{split}_ranks.csv", index=False)
