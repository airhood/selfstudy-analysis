import csv
import json
from pathlib import Path

DATA_DIR = Path("data/raw")
AUDIT_FILE = Path("data/processed/day_audit.csv")
OUT_FILE = Path("data/processed/applications.csv")
ROOM_FILE = Path("data/processed/rooms.csv")

with AUDIT_FILE.open(encoding="utf-8-sig", newline="") as f:
    operating_days = {
        row["date"] for row in csv.DictReader(f)
        if int(row["operating"]) == 1
    }

records = []
rooms = {}  # 장소 id -> (이름, 정원)
for path in sorted(DATA_DIR.glob("????-??-??.json")):
    if path.stem not in operating_days:
        continue

    data = json.loads(path.read_text(encoding="utf-8"))
    for item in data:
        if any(item.get(key) is None for key in ("studentId", "roomId", "period")):
            continue
        # REJECTED(반려)는 실제 이용 장소가 아니므로 제외한다. APPROVED, PENDING은 유지한다.
        if item.get("status") == "REJECTED":
            continue
        room = item.get("room") or {}
        rooms[item["roomId"]] = (room.get("name", ""), room.get("capacity"))
        records.append({
            "date": path.stem,
            "student_id": str(item["studentId"]),
            "period": item["period"],
            "room_id": item["roomId"],
            "status": item.get("status", ""),
        })

student_ids = {sid: i for i, sid in enumerate(sorted({r["student_id"] for r in records}))}
for row in records:
    row["student_id"] = student_ids[row["student_id"]]

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
with OUT_FILE.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["date", "student_id", "period", "room_id", "status"])
    writer.writeheader()
    writer.writerows(records)

with ROOM_FILE.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["room_id", "name", "capacity"])
    for room_id in sorted(rooms):
        writer.writerow([room_id, rooms[room_id][0], rooms[room_id][1]])

print(f"Saved: {OUT_FILE} ({len(records)} rows), {ROOM_FILE} ({len(rooms)} rooms)")
