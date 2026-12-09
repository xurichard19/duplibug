from pathlib import Path
import re
import networkx as nx
import pandas as pd
import requests

raw = Path("data/raw")
raw.mkdir(parents=True, exist_ok=True)
url = "https://raw.githubusercontent.com/av9ash/gitbugs/main/firefox"


# download firefox issue ids and descriptions
for name in ["Firefox_bugs.csv.zip", "Firefox_bugs-combined.csv"]:
    (raw / name).write_bytes(requests.get(f"{url}/{name}").content)


# save reports and duplicate pairs
processed = Path("data/processed")
processed.mkdir(parents=True, exist_ok=True)

reports = pd.read_csv(raw / "Firefox_bugs.csv.zip", keep_default_na=False)
reports = reports[["Issue id", "Summary", "Description", "Created"]]
reports.columns = ["issue_id", "summary", "description", "created_at"]


# clean duplication hints
issue_url = r"\b(?:https?://[\w.-]+|bugzilla\.mozilla\.org|bugzil\.la|github\.com)/(?:show_bug\.cgi\?[^\s<>]*?\bid=\d+|(?<=bugzil\.la/)\d+|(?:[\w.-]+/)*issues?/(?:detail\?id=)?\d+)(?:[#&][\w=&%-]+)?"
issue_id = r"\b(?:bugs?|issues?|tickets?)\s*(?:ids?\s*)?[:#-]?\s*\d+\b|(?<!\w)#\d+\b"
ref = rf"(?:{issue_url}|{issue_id}|\d{{5,}}\b|(?:that|this|another) (?:bug|issue|report))"
hint = rf"\b(?:dup(?:e|licate)? (?:of|for|after)|clone of|same (?:bug|issue|problem) as(?: in)?|likely the same as)\s+{ref}"
note = r"\b(?:mark(?:ed)? (?:this |it )?(?:as )?(?:a )?duplicate|resolved as (?:a )?duplicate|(?:this|that) (?:bug |issue |report )?is (?:a )?dupe)\b"
references = re.compile(rf"{hint}|{issue_url}|{issue_id}|{note}", re.I)
known_ids = set(reports["issue_id"].astype(str))

def clean_text(text):
    text = references.sub("[redacted]", text)
    # catch bare issue ids without removing unrelated numbers
    return re.sub(r"\b\d{5,}\b", lambda m: "[redacted]" if m[0] in known_ids else m[0], text)

for column in ["summary", "description"]:
    reports[column] = reports[column].map(clean_text)

reports.to_csv(processed / "reports.csv", index=False)

duplicates = pd.read_csv(raw / "Firefox_bugs-combined.csv")
duplicates.columns = ["issue_id", "duplicate_id"]
duplicates["duplicate_id"] = duplicates["duplicate_id"].str.split(",")
duplicates = duplicates.explode("duplicate_id")
duplicates["duplicate_id"] = duplicates["duplicate_id"].str.strip().astype(int)
duplicates.to_csv(processed / "duplicates.csv", index=False)


# group issues connected by duplicate links
graph = nx.from_pandas_edgelist(duplicates, "issue_id", "duplicate_id")
groups = []
for component in nx.connected_components(graph):
    group_id = min(component)
    groups.extend((issue_id, group_id) for issue_id in component)

pd.DataFrame(groups, columns=["issue_id", "group_id"]).to_csv(processed / "groups.csv", index=False)
