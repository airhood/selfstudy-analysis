import csv
import json
import matplotlib.pyplot as plt
import numpy as np
from common import RESULT_DIR, PROCESSED, setup_korean_font, make_confusion_matrix, load_class_names, load_dataset, load_rooms, calc_precision_recall

setup_korean_font()

data = load_dataset()
rooms = load_rooms()
n_classes = int(data['n_classes'])
test_mask = data['split'] == 2

class_room = {}
with open(PROCESSED / "room_classes.csv", encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if r['room_id'] != 'other':
            class_room[int(r['class'])] = int(r['room_id'])

REACH_RATIO = 0.9  # 정원 도달
ALERT_RATIO = 0.8  # 정원 도달 임박

MODELS = {
    "baseline1": "baseline1_probs.npy",
    "baseline2": "baseline2_probs.npy",
    "P_only": "P_only_seed0_probs.npy",
    "ModelA": "ModelA_seed0_probs.npy",
    "ModelB": "ModelB_seed0_probs.npy",
}

y = data['y'][test_mask]
groups = data['day'][test_mask] * 3 + data['period'][test_mask]
group_ids = np.unique(groups)
actual = np.array([np.bincount(y[groups == g], minlength=n_classes) for g in group_ids])

print(f"test groups: {len(group_ids)}")
saved = {}
for name, filename in MODELS.items():
    probs = np.load(RESULT_DIR / filename)[test_mask]
    expected = np.array([probs[groups == g].sum(axis=0) for g in group_ids])
    saved[name] = expected

    tp, fp, fn, tn = 0, 0, 0, 0
    errors = []
    for c, room_id in class_room.items():
        cap = rooms[room_id][1]
        errors.extend(np.abs(expected[:,c] - actual[:,c]))
        real = actual[:,c] >= REACH_RATIO * cap
        alert = expected[:,c] >= ALERT_RATIO * cap
        tp += int((real & alert).sum())
        fp += int((~real & alert).sum())
        fn += int((real & ~alert).sum())
        tn += int((~real & ~alert).sum())
    recall = tp / (tp + fn) if tp + fn != 0 else 0
    precision = tp / (tp + fp) if tp + fp != 0 else 0
    print(f"{name:<20}{np.mean(errors):>12.3f}{recall:>12.3f}{precision:>12.3f}  (reach: {tp + fn})")


c = 0  # 사름터
room_name, cap = rooms[class_room[c]]
first_preiod = [i for i, g in enumerate(group_ids) if g % 3 == 0]  # 1교시
plt.figure(figsize=(10, 4))
plt.plot(actual[first_preiod, c], label='실제 인원', color='black', marker='o', markersize=3)
plt.plot(saved['baseline2'][first_preiod, c], label='baseline2 expected', alpha=0.7)
plt.plot(saved['ModelA'][first_preiod, c], label='ModelA expected', alpha=0.7)
plt.axhline(cap, color='red', linestyle='--', label=f"cap: {cap}")
plt.title(f"{room_name} period 1 : actual vs expected")
plt.xlabel("test days")
plt.ylabel("demand")
plt.legend()
plt.tight_layout()
plt.savefig(RESULT_DIR / "demand_actual_vs_pred.png", dpi=150)


last = first_preiod[-1]
print("\nlast period inference (Model A)")
print(f"{'room':<14}{'cap':>5}{'expected':>8}{'actual':>8}")
for c, room_id in class_room.items():
    name, cap = rooms[room_id]
    if cap >= 14 and c < 6:
        print(f"{name:<14}{cap:>5}{saved['ModelA'][last, c]:>8.1f}{actual[last, c]:>8}")


class_names = load_class_names()
y_test = data['y'][test_mask]
print("\nEvaluation Matrics")
for name, filename in MODELS.items():
    pred = np.load(RESULT_DIR / filename)[test_mask].argmax(axis=1)
    precision, recall = calc_precision_recall(y_test, pred, n_classes)
    print(f"{name:<15}{(pred == y_test).mean():>12.4f}{precision:>12.4f}{recall:>12.4f}")


with open(RESULT_DIR / "models_summary.json", encoding='utf-8') as f:
    summary = json.load(f)['summary']
with open(RESULT_DIR / "baselines.json", encoding='utf-8') as f:
    baselines = json.load(f)

labels, acc_mean, acc_std, f1_mean, f1_std = [], [], [], [], []
for name, r in baselines.items():
    labels.append(name)
    acc_mean.append(r['acc'])
    acc_std.append(0)
    f1_mean.append(r['f1'])
    f1_std.append(0)
for name, r in summary.items():
    labels.append(name)
    acc_mean.append(r['acc'][0])
    acc_std.append(r['acc'][1])
    f1_mean.append(r['f1'][0])
    f1_std.append(r['f1'][1])

x = np.arange(len(labels))
plt.figure(figsize=(10, 4))
plt.bar(x - 0.2, acc_mean, 0.4, yerr=acc_std, capsize=3, label="Accuracy")
plt.bar(x + 0.2, f1_mean, 0.4, yerr=f1_std, capsize=3, label="F1")
plt.xticks(x, labels, fontsize=8)
plt.ylabel("score")
plt.ylim(0, 0.65)
plt.title("Model Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(RESULT_DIR / "model_comparison.png", dpi=150)
plt.close()


pred_a = np.load(RESULT_DIR / MODELS['ModelA'])[test_mask].argmax(axis=1)
matrix = make_confusion_matrix(y_test, pred_a, n_classes)
row_ratio = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
plt.figure(figsize=(9, 8))
plt.imshow(row_ratio, cmap='Blues', vmin=0, vmax=1)
for i in range(n_classes):
    for j in range(n_classes):
        if matrix[i, j] > 0:
            plt.text(j, i, matrix[i, j], ha="center", va="center", fontsize=6, color="white" if row_ratio[i, j] > 0.5 else "black")
plt.xticks(range(n_classes), class_names, rotation=60, ha="right", fontsize=7)
plt.yticks(range(n_classes), class_names, fontsize=7)
plt.xlabel("expected")
plt.ylabel("actual")
plt.title("Confusion matrix (Model A)")
plt.colorbar(label="ratio")
plt.tight_layout()
plt.savefig(RESULT_DIR / "confusion_matrix_modelA.png", dpi=150)
plt.close()

print("\n[precision recall by room (ModelA)]")
print(f"{'room':<14}{'real':>8}{'precision':>12}{'recall':>12}")
for c in range(n_classes):
    tp = matrix[c, c]
    pred_count = matrix[:, c].sum()
    real_count = matrix[c].sum()
    precision = tp / pred_count if pred_count != 0 else 0
    recall = tp / real_count if real_count != 0 else 0
    print(f"{class_names[c]:<14}{real_count:>8}{precision:>12.3f}{recall:12.3f}")

print("\nSaved: demand_actual_vs_pred.png, model_comparison.png, confusion_matrix_modelA.png")
