import argparse
from pathlib import Path
import numpy as np
import pandas as pd

if __package__:
    from . import bm25, dense
else:
    import bm25, dense


def load_reports():
    reports = pd.read_csv("data/processed/reports.csv", keep_default_na=False)
    reports["created_at"] = pd.to_datetime(reports["created_at"], utc=True, format="mixed")
    if reports["created_at"].isna().any() or reports["issue_id"].duplicated().any():
        raise ValueError("reports need unique issue ids and valid timestamps")
    reports = reports.sort_values(["created_at", "issue_id"]).reset_index(drop=True)
    text = reports["summary"] + " " + reports["description"]
    reports["text"] = text.str.replace("[redacted]", " ", regex=False).str.strip()
    return reports


def top100(ids, scores):
    order = np.lexsort((ids, -scores))[:100]
    return list(zip(ids[order].tolist(), scores[order].tolist()))


def rrf(keyword, semantic):
    scores = {}
    for matches in [keyword, semantic]:
        for rank, (issue_id, _) in enumerate(matches, 1):
            scores[issue_id] = scores.get(issue_id, 0) + 1 / (60 + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:20]


class Retriever:
    def __init__(self, reports):
        self.ids = reports["issue_id"].to_numpy()
        self.rows = pd.Index(self.ids)
        self.times = reports["created_at"]
        texts = reports["text"].tolist()
        self.bm25 = bm25.BM25(texts)
        self.embeddings = dense.load_embeddings(self.ids, texts)

    def rankings(self, query_id):
        query = self.rows.get_loc(query_id)
        # reports are sorted by time. exclude the entire timestamp of the query
        end = self.times.searchsorted(self.times.iloc[query], side="left")
        older = self.ids[:end]
        keyword = top100(older, self.bm25.score(query, end))
        semantic = top100(older, dense.score(self.embeddings, query, end))
        return {"bm25": keyword[:20], "dense": semantic[:20], "hybrid": rrf(keyword, semantic)}

    def search_text(self, text, created_at):
        end = self.times.searchsorted(created_at, side="left")
        if not end:
            return []
        older = self.ids[:end]
        vector = dense.encoder().encode(text, normalize_embeddings=True)
        keyword = top100(older, self.bm25.score_text(text, end))
        semantic = top100(older, self.embeddings[:end] @ vector)
        return rrf(keyword, semantic)

    def retrieve(self, query_id):
        matches = self.rankings(query_id)
        return matches["bm25"], matches["hybrid"]


def run_batch(retriever, queries, output=Path("data/results")):
    results = {"bm25": [], "dense": [], "hybrid": []}
    for query_id in dict.fromkeys(queries):
        for name, matches in retriever.rankings(query_id).items():
            for rank, (candidate, score) in enumerate(matches, 1):
                results[name].append((query_id, candidate, rank, score))

    output.mkdir(parents=True, exist_ok=True)
    columns = ["query_id", "candidate_id", "rank", "score"]
    for name, rows in results.items():
        frame = pd.DataFrame(rows, columns=columns)
        frame.to_csv(output / f"{name}_top20.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--query_id", type=int)
    mode.add_argument("--queries", help="csv with a query_id column")
    mode.add_argument("--build", action="store_true")
    args = parser.parse_args()

    reports = load_reports()
    retriever = Retriever(reports)
    if args.query_id is not None:
        titles = reports.set_index("issue_id")["summary"]
        print(args.query_id, titles[args.query_id])
        for name, matches in retriever.rankings(args.query_id).items():
            print(f"\n{name}")
            for rank, (candidate, score) in enumerate(matches, 1):
                print(f"{rank:2}  {candidate}  {score:.6f}  {titles[candidate]}")
    elif args.queries:
        run_batch(retriever, pd.read_csv(args.queries)["query_id"])
    else:
        print("embedding shape:", retriever.embeddings.shape)
