import json
import sqlite3
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from src.demo import fields, search
from src.retrieve import Retriever, load_reports

st.set_page_config(page_title="DupliBug · Firefox report search", page_icon="🔎", layout="centered")
st.title("DupliBug")
st.caption("Find earlier Firefox reports with similar symptoms and reproduction steps.")


@st.cache_resource
def search_index():
    reports = load_reports()
    return reports.set_index("issue_id"), Retriever(reports)


def show_results(report):
    if not report["matches"]:
        st.info("No earlier reports were available to search.")
        return
    st.subheader("Potential duplicates")
    for rank, match in enumerate(report["matches"], 1):
        with st.container(border=True):
            issue = match["issue_id"]
            st.caption(f"Rank {rank}　 ·　 Match score {match['score']}/100")
            st.subheader(match["title"], anchor=False)
            st.markdown(f"[Firefox report #{issue}](https://bugzilla.mozilla.org/show_bug.cgi?id={issue})")
            st.text(match["reason"])
            if match["difference"]:
                st.markdown("**Reported difference**")
                st.text(match["difference"])
            with st.expander("Compare source excerpts"):
                query, candidate = report["evidence"], match["evidence"]
                options = [f for f in fields if query[f] or candidate[f]]
                if not options:
                    st.caption("Neither report supplied evidence in the five fields.")
                    continue
                preferred = match["field"]
                field = st.selectbox("Evidence field", options,
                                     index=options.index(preferred) if preferred in options else 0,
                                     format_func=lambda f: f.replace("_", " ").capitalize(),
                                     key=f"field-{rank}-{issue}-{report['title']}")
                for column, name, item in zip(st.columns(2), ["Query report", "Candidate report"],
                                              [query[field], candidate[field]]):
                    column.markdown(f"**{name}**")
                    if item:
                        column.text(item["quote"])
                    else:
                        column.caption("Not stated in this report.")


mode = st.radio("Report source", ["Saved examples", "New report"], horizontal=True, label_visibility="collapsed")
if mode == "Saved examples":
    examples = json.loads((Path(__file__).parent / "examples/saved_reports.json").read_text())
    choice = st.selectbox("Saved Firefox report", range(len(examples)),
                          format_func=lambda i: f"#{examples[i]['issue_id']} · {examples[i]['title']}")
    report = examples[choice]
    with st.expander("Read query report"):
        st.text(report["description"])
    show_results(report)
else:
    with st.form("search"):
        title = st.text_input("Report title")
        description = st.text_area("Description", placeholder="What happened? What steps triggered it?", height=140)
        st.caption("Searches reports filed before now. Extracts evidence and scores up to 20 candidates using the configured API.")
        submit = st.form_submit_button("Find duplicates", type="primary")
    if submit:
        st.session_state.pop("result", None)
        if not title.strip():
            st.warning("Enter a report title.")
        else:
            try:
                with st.spinner("Searching earlier reports and comparing evidence…"):
                    reports, retriever = search_index()
                    st.session_state.result = search(title.strip(), description.strip(), pd.Timestamp.now(tz="UTC"),
                                                     reports, retriever)
            except FileNotFoundError:
                st.error("The local report data is missing. Run python3 src/etl.py from the project root.")
            except (ValueError, OSError, sqlite3.Error, requests.RequestException) as error:
                st.error(f"Search could not finish. {error}")
    if "result" in st.session_state:
        st.caption(f"Results for {st.session_state.result['title']}")
        show_results(st.session_state.result)
