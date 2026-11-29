# (s, d, p)

import csv
from collections import Counter
from datetime import date
import numpy as np
from common import PERIODS, PROCESSED, load_applications, split_dates

SEQ_LEN = 20  # Temporal Window Size
MIN_ROOM_SHARE = 0.01  # 기타 threshold

rows = load_applications()
days = sorted({r['date'] for r in rows})
day_index = {d: i for i, d in enumerate(days)}
students = sorted({r['student_id'] for r in rows})
n_days, n_students = len(days), len(students)

train_days, val_days, test_days = split_dates(days)
split_of_day = {d: i for i, split in enumerate([train_days, val_days, test_days]) for d in split}
print(f"days: {n_days}, train: {len(train_days)} / val: {len(val_days)} / test: {len(test_days)}")

train_set = set(train_days)
train_count = Counter(r['room_id'] for r in rows if r['date'] in train_set)
n_train_rows = sum(train_count.values())
kept_rooms = [room for room, n in train_count.most_common() if n / n_train_rows >= MIN_ROOM_SHARE]
room_to_class = {room: i for i, room in enumerate(kept_rooms)}
other = len(kept_rooms)
n_classes = other + 1
none = n_classes
print(f"room classes: {n_classes} ({len(kept_rooms)} + other)")

with (PROCESSED / "room_classes.csv").open('w', encoding='utf-8-sig', newline="") as f:
    w = csv.writer(f)
    w.writerow(['class', 'room_id'])
    for room in kept_rooms:
        w.writerow([room_to_class[room], room])
    w.writerow([other, 'other'])

grid = np.full((n_days, n_students, len(PERIODS)), none, dtype=np.int64)
student_index = {s: i for i, s in enumerate(students)}
for r in rows:
    d = day_index[r['date']]
    s = student_index[r['student_id']]
    p = PERIODS.index(r['period'])
    grid[d, s, p] = room_to_class.get(r['room_id'], other)

weekday_of_day = np.array([date.fromisoformat(d).weekday() for d in days])

counts_all = np.zeros((n_students, n_classes))
counts_p = np.zeros((n_students, len(PERIODS), n_classes))

pref_day = np.zeros((n_days, n_students, n_classes))
last_day = np.full((n_days, n_students, len(PERIODS)), none, dtype=np.int64)

samples = {"day": [],
           "student": [],
           "period": [],
           "y": [],
           "pref": [],
           "pref_p": [],
           "seq_room": [],
           "seq_wd": [],
           "weekday": [],
           "split": []}

for d in range(n_days):
    for s in range(n_students):
        total = counts_all[s].sum()
        if total > 0:
            pref_day[d, s] = counts_all[s] / total
    if d > 0:
        last_day[d] = grid[d - 1]

    for s in range(n_students):
        for p in range(len(PERIODS)):
            y = grid[d, s, p]
            if y == none or d == 0:
                continue

            seq_room = np.full(SEQ_LEN, none, dtype=np.int64)
            seq_wd = np.full(SEQ_LEN, 7, dtype=np.int64)
            past = list(range(max(0, d - SEQ_LEN), d))

            assert all(pd < d for pd in past)

            for k, pd in enumerate(past):
                pos = SEQ_LEN - len(past) + k
                seq_room[pos] = grid[pd, s, p]
                seq_wd[pos] = weekday_of_day[pd]

            pref = pref_day[d, s].copy()
            total_p = counts_p[s, p].sum()
            pref_p = counts_p[s, p] / total_p if total_p > 0 else np.zeros(n_classes)

            samples["day"].append(d)
            samples["student"].append(s)
            samples["period"].append(p)
            samples["y"].append(y)
            samples["pref"].append(pref)
            samples["pref_p"].append(pref_p)
            samples["seq_room"].append(seq_room)
            samples["seq_wd"].append(seq_wd)
            samples["weekday"].append(weekday_of_day[d])
            samples["split"].append(split_of_day[days[d]])

    for s in range(n_students):
        for p in range(len(PERIODS)):
            c = grid[d, s, p]
            if c != none:
                counts_all[s, c] += 1
                counts_p[s, p, c] += 1

out = {k: np.array(v) for k, v in samples.items()}
np.savez_compressed(PROCESSED / "dataset.npz", pref_day=pref_day, last_day=last_day,
                    n_classes=n_classes, none_id=none, **out)

print(f"\nnum samples: {len(out['y'])}")
for name, code in [("train", 0), ("val", 1), ("test", 2)]:
    print(f"{name}: {(out['split'] == code).sum()}")
print(f"ratio of 'other' class: {(out['y'] == other).mean() * 100:.1f}%")
