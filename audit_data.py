import csv
import json
from pathlib import Path

DATA_DIR = Path("data/raw")
OUT_FILE = Path("data/processed/day_audit.csv")
MIN_STUDENTS = 50

rows = []

for path in sorted(DATA_DIR.glob("????-??-??.json")):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print(f"read failed: {path.name}")
        continue

    if not isinstance(data, list):
        print(f"unexpected data format: {path.name}")
        continue

    records = [
        x for x in data
        if isinstance(x, dict)
        and x.get("studentId") not in (None, "")
        and x.get("roomId") is not None
        and x.get("period") is not None
    ]

    students = {x["studentId"] for x in records}
    rows.append({
        "date": path.stem,
        "students": len(students),
        "records": len(records),
        "operating": int(len(students) >= MIN_STUDENTS),
    })

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
with OUT_FILE.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["date", "students", "records", "operating"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved: {OUT_FILE}")
