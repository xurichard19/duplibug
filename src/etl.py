from pathlib import Path
import networkx as nx
import pandas as pd
import requests

if __package__:
    from .clean import clean_text
else:
    from clean import clean_text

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
known_ids = set(reports["issue_id"].astype(str))
for column in ["summary", "description"]:
    reports[column] = reports[column].map(lambda text: clean_text(text, known_ids))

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
