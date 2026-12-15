import re
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import requests
from dotenv import load_dotenv
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .clean import clean_text
from .rerank_direct import score_pair
from .rerank_structured import extract, fields, ranking_prompt

cache_dir = Path("data/results/structured")


def api_settings():
    load_dotenv(".env")
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("set OPENAI_API_KEY in .env to search a new report")
    url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    return key, url, os.getenv("OPENAI_MODEL", "gpt-4.1-mini-2025-04-14")


def explain(query, candidate):
    # choose an excerpt pair with shared terms, preferring symptoms and triggers
    labels = {"symptom": "symptoms", "reproduction_steps": "steps", "error_message": "errors",
              "component": "components"}
    stop = ENGLISH_STOP_WORDS | {"firefox", "browser", "user", "using", "shows", "reported", "report"}
    field = "symptom"
    shared = []
    for name in labels:
        if not query[name] or not candidate[name]:
            continue
        left = re.findall(r"[\w]+", query[name]["value"].lower())
        right = set(re.findall(r"[\w]+", candidate[name]["value"].lower()))
        overlap = list(dict.fromkeys(t for t in left if len(t) > 2 and t in right and t not in stop))
        if len(overlap) > len(shared):
            field, shared = name, overlap

    if shared:
        words = ", ".join(shared[:4])
        reason = f"The {labels[field]} in both reports mention {words}."
    else:
        reason = "There is little explicit wording in common in the extracted fields."
    if candidate["symptom"]:
        reason += " The candidate describes “" + candidate["symptom"]["value"][:220].rstrip() + "”."
    difference = None
    if query["environment"] and candidate["environment"]:
        platforms = {"Windows": r"windows", "macOS": r"macos|mac os|macintosh",
                     "Android": r"android", "Linux": r"linux|ubuntu|debian|fedora"}
        def systems(report):
            text = report["environment"]["value"]
            return [os_name for os_name, pattern in platforms.items() if re.search(pattern, text, re.I)]
        left, right = systems(query), systems(candidate)
        if left and right and set(left).isdisjoint(right):
            difference = f"The query reports {' / '.join(left)}. The candidate reports {' / '.join(right)}."
    if not difference and query["error_message"] and candidate["error_message"]:
        left, right = query["error_message"]["quote"], candidate["error_message"]["quote"]
        if left.strip().casefold() != right.strip().casefold():
            difference = "The reports quote different error text. Select Error message below to compare it."
    return {"reason": reason, "difference": difference, "field": field}


def search(title, description, created_at, reports, retriever):
    known_ids = set(reports.index.astype(str))
    text = clean_text(f"{title} {description}", known_ids).replace("[redacted]", " ").strip()
    if not text:
        raise ValueError("enter a title or description with some report text")
    api_key, url, model = api_settings()
    pool = retriever.search_text(text, created_at)
    if not pool:
        return {"title": title, "evidence": {}, "matches": []}
    cache_dir.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session, closing(sqlite3.connect(cache_dir / "evidence.sqlite")) as evidence_db, \
            closing(sqlite3.connect(cache_dir / "scores.sqlite")) as scores_db:
        session.headers.update({"Authorization": f"Bearer {api_key}"})
        evidence_db.execute("create table if not exists reports (key text primary key, evidence text)")
        scores_db.execute("create table if not exists scores (key text primary key, score integer)")

        def evidence(raw):
            raw = raw[:6000]
            # reuse a valid single-line fallback before retrying ordinary extraction
            if len(raw.splitlines()) == 1:
                saved = extract(session, evidence_db, url, model, raw, line_one=True, cached_only=True)
                if saved is not None:
                    return saved
            try:
                return extract(session, evidence_db, url, model, raw)
            except ValueError:
                if len(raw.splitlines()) != 1:
                    raise
                return extract(session, evidence_db, url, model, raw, line_one=True)

        query = evidence(text)
        matches = []
        for issue, _ in pool:
            row = reports.loc[issue]
            candidate = evidence(row.text)
            # use the field order from the evaluated reranker for identical cache keys
            score = score_pair(session, scores_db, url, model,
                               {f: query[f] for f in fields}, {f: candidate[f] for f in fields}, ranking_prompt)
            matches.append({"issue_id": issue, "title": row.summary, "score": score, "evidence": candidate})
        matches.sort(key=lambda m: m["score"], reverse=True)
        matches = matches[:5]
        for m in matches:
            m.update(explain(query, m["evidence"]))
    return {"title": title, "description": description, "evidence": query, "matches": matches}
