from pathlib import Path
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
reports.to_csv(processed / "reports.csv", index=False)

duplicates = pd.read_csv(raw / "Firefox_bugs-combined.csv")
duplicates.columns = ["issue_id", "duplicate_id"]
duplicates["duplicate_id"] = duplicates["duplicate_id"].str.split(",")
duplicates = duplicates.explode("duplicate_id")
duplicates["duplicate_id"] = duplicates["duplicate_id"].str.strip().astype(int)
duplicates.to_csv(processed / "duplicates.csv", index=False)


