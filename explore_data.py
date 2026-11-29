import csv
from collections import Counter, defaultdict
from datetime import date
import matplotlib.pyplot as plt
from common import RESULT_DIR, PROCESSED, setup_korean_font, load_applications, load_rooms

setup_korean_font()
RESULT_DIR.mkdir(exist_ok=True)

rows = load_applications()
rooms = load_rooms()
print(f"rows: {len(rows)}")
print(f"students: {len({r['student_id'] for r in rows})}")
print(f"days : {len({r['date'] for r in rows})}")

room_ids = [r['room_id'] for r in rows]
room_count = Counter(room_ids)
print("\n Top 10 rooms")
for room_id, n in room_count.most_common(10):
    name, cap = rooms[room_id]
    print(f"{room_id:>3} {name:<12}/{cap:>3} ({n / len(rows) * 100:5.1f}%)")
print(f"total rooms: {len(room_count)}")

WEEKDAY_NAMES = "월화수목금토일"
days_by_weekend = defaultdict(set)
for r in rows:
    d = date.fromisoformat(r['date'])
    days_by_weekend[d.weekday()].add(r['date'])
print("Days by weekend")
for w in range(7):
    print(f"{WEEKDAY_NAMES[w]}: {len(days_by_weekend[w])}")

people = Counter((r['date'], r['period'], r['room_id']) for r in rows)
room_ratios = []
full_by_room = Counter()
total_by_room = Counter()
for (d, p, room_id), n in people.items():
    ratio = n / rooms[room_id][1]
    room_ratios.append(ratio)
    total_by_room[room_id] += 1
    if ratio >= 0.9: # 90% 이상 점유 시 full로 간주
        full_by_room[room_id] += 1

print(f"\nroom_ratios: {len(room_ratios)}")
print(f"threshold 90%: {sum(r >= 0.9 for r in room_ratios)} ({sum(r >= 0 for r in room_ratios) / len(room_ratios) * 100:.1f}%)")
print(f"threshold 100%: {sum(r > 1 for r in room_ratios)}")
print(f"Top 6 rooms threshold 90%")
for room_id, _ in room_count.most_common(6):
    print(f"{rooms[room_id][0]:<12} {full_by_room[room_id]}/{total_by_room[room_id]}")

ratios_by_student = defaultdict(Counter)
for r in rows:
    ratios_by_student[r['student_id']][r['room_id']] += 1
top_share = sorted(c.most_common(1)[0][1] / sum(c.values()) for c in ratios_by_student.values())
print(f"[top room ratio by student] mid: {top_share[len(top_share) // 2]:.2f}, min: {top_share[0]:.2f}, max: {top_share[-1]:.2f}")

room_by_day = defaultdict(dict)
for r in rows:
    room_by_day[(r['date'], r['student_id'])][r['period']] = r['room_id']
same, total = 0, 0
for day in room_by_day.values():
    if 1 in day and 2 in day:
        total += 1
        same += (day[1] == day[2])
print(f"ratio period 1, 2 same: {same / total * 100:.1f}%")

with open(PROCESSED / 'room_usage_summary.csv', 'w', encoding='utf-8-sig', newline="") as f:
    w = csv.writer(f)
    w.writerow(['room_id', 'name', 'capacity', 'recors', 'share'])
    for room_id, n in room_count.most_common():
        w.writerow([room_id, rooms[room_id][0], rooms[room_id][1], n, round(n / len(rows), 4)])

top = room_count.most_common(10)
plt.figure(figsize=(9, 4))
plt.bar([f"{rooms[r][0]}\n(cap {rooms[r][1]})" for r, _ in top], [n / len(rows) * 100 for _, n in top])
plt.ylabel("ratio (%)")
plt.title("Room Ratio (top 10)")
plt.xticks(fontsize=8)
plt.tight_layout()
plt.savefig(RESULT_DIR / "explore_room_share.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 4))
top_rooms = [r for r, _ in room_count.most_common(6)]
for room_id in top_rooms:
    values = [n / rooms[room_id][1] for (d, p, r), n in people.items() if r == room_id]
    plt.hist(values, bins=20, range=(0, 1.2), alpha=0.5, label=rooms[room_id][0])
plt.axvline(0.9, color="red", linestyle="--", label="90%")
plt.xlabel("occupancy ratio")
plt.ylabel("num (day, period)")
plt.title("top rooms occupancy dist")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig(RESULT_DIR / "explore_occupancy.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
plt.hist(top_share, bins=15)
plt.xlabel("top room ratio by student")
plt.ylabel("num students")
plt.title("top room ratio dist by student")
plt.tight_layout()
plt.savefig(RESULT_DIR / "explore_student_top_share.png", dpi=150)
plt.close()
print("\nSaved: explore_room_share.png, explore_occupancy.png, explore_student_top_share.png")
