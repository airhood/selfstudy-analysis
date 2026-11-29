import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from common import RESULT_DIR, get_device, load_class_names, load_dataset, setup_korean_font, to_device
from model import SelfStudyDataset, SelfStudyModel

setup_korean_font()

data = load_dataset()
dataset = SelfStudyDataset(data)
n_classes = int(data['n_classes'])
none = int(data['none_id'])
n_students = data['pref_day'].shape[1]
device = get_device()
test_idx = np.where(data['split'] == 2)[0]
WEEKDAY_NAMES = "월화수목금토일"


def load_model(filename, enable_t, enable_r):
    model = SelfStudyModel(n_classes, n_students, enable_temporal=enable_t, enable_relational=enable_r)
    model.load_state_dict(torch.load(RESULT_DIR / filename))
    model.to(device)
    model.eval()
    return model


def run(model, idx, change=None):
    probs, attn_t, attn_r, gates = [], [], [], []
    with torch.no_grad():
        for batch, _ in DataLoader(Subset(dataset, idx), batch_size=512):
            batch = to_device(batch, device)
            if change is not None:
                change(batch)
            logits = model(batch)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            gates.append(model.gate_weights.cpu().numpy())
            if model.attn_t is not None:
                attn_t.append(model.attn_t.cpu().numpy())
            if model.attn_r is not None:
                attn_r.append(model.attn_r.cpu().numpy())
    return (np.concat(probs), np.concat(attn_t) if attn_t else None,
            np.concat(attn_r) if attn_r else None, np.concat(gates))


y = data['y'][test_idx]
model_a = load_model("ModelA_seed0.pt", True, False)
probs_a, attn_t, _, gate_a = run(model_a, test_idx)
g = gate_a.mean(axis=0)
print(f"[Gate 평균] Model A: 개인 {g[0]:.3f} / 시간 {g[1]:.3f}")

heat = np.zeros((7, 7))
count = np.zeros((7, 7))
for k, i in enumerate(test_idx):
    target_weekday = data['weekday'][i]
    for pos in range(attn_t.shape[1]):
        past_weekday = data['seq_wd'][i][pos]
        if past_weekday < 7:
            heat[target_weekday, past_weekday] += attn_t[k, pos]
            count[target_weekday, past_weekday] += 1
heat = heat / np.maximum(count, 1)

plt.figure(figsize=(6, 5))
plt.imshow(heat, cmap='Blues')
plt.xticks(range(7), list(WEEKDAY_NAMES))
plt.yticks(range(7), list(WEEKDAY_NAMES))
plt.xlabel("past weekdays")
plt.ylabel("predict target weekdays")
plt.title("Temporal Attention (ModelA)")
plt.colorbar()
plt.tight_layout()
plt.savefig(RESULT_DIR / "attention_weekday_heatmap.png", dpi=150)
diag = np.mean([heat[w, w] for w in range(7)])
off = np.mean([heat[a, b] for a in range(7) for b in range(7) if a != b])
print(f"[Weekday Attention] diag: {diag:.4f}, off: {off:.4f}")

mean_attn = attn_t.mean(axis=0)  # 0 = oldest, 19 = most recent
print("[Attention by position] oldest ... most recent")
print(np.round(mean_attn, 3))

plt.figure(figsize=(7, 4))
plt.bar(range(len(mean_attn)), mean_attn)
plt.xticks(range(len(mean_attn)), [str(len(mean_attn) - k) for k in range(len(mean_attn))])
plt.xlabel("operating days before the target day")
plt.ylabel("mean attention")
plt.title("Temporal Attention by position (ModelA)")
plt.tight_layout()
plt.savefig(RESULT_DIR / "attention_time_position.png", dpi=150)

true_prob = probs_a[np.arange(len(y)), y]
rng = np.random.RandomState(0)
top_pos = attn_t.argmax(axis=1)
rand_pos = rng.randint(0, attn_t.shape[1], size=len(y))


def make_mask_change(positions, start):
    def change(batch):
        n = batch['seq_room'].shape[0]
        rows = np.arange(n)
        cols = positions[start:start + n]
        batch['seq_room'][rows, cols] = none
        batch['seq_wd'][rows, cols] = 7  # 7 = padding
    return change


for label, positions in [("top-attention day", top_pos), ("random day", rand_pos)]:
    changed = []
    for start in range(0, len(test_idx), 512):
        idx = test_idx[start:start + 512]
        p, _, _, _ = run(model_a, idx, change=make_mask_change(positions, start))
        changed.append(p)
    changed = np.concat(changed)
    drop = true_prob - changed[np.arange(len(y)), y]
    acc = (changed.argmax(axis=1) == y).mean()
    print(f"[Masking] {label}: true-class prob drop {drop.mean():+.4f}, accuracy {acc:.4f} (original {(probs_a.argmax(axis=1) == y).mean():.4f})")

model_b = load_model("ModelB_seed0.pt", True, True)
probs_b, _, attn_r, gate_b = run(model_b, test_idx)
g = gate_b.mean(axis=0)
print(f"[Gate 평균] Model B: 개인 {g[0]:.3f} / 시간 {g[1]:.3f} / 학생관계 {g[2]:.3f}")

matrix = np.zeros((n_students, n_students))  # (target, referenced)
count_s = np.zeros(n_students)
for k, i in enumerate(test_idx):
    s = data['student'][i]
    matrix[s] += attn_r[k]
    count_s[s] += 1
matrix = matrix / np.maximum(count_s, 1)[:, None]

plt.figure(figsize=(6, 5))
plt.imshow(matrix, cmap='Reds', vmax=np.percentile(matrix, 99.5))
plt.xlabel("referenced student (anonymous id)")
plt.ylabel("target student (anonymous id)")
plt.title("Relational Attention (ModelB, test mean)")
plt.colorbar()
plt.tight_layout()
plt.savefig(RESULT_DIR / "attention_student_matrix.png", dpi=150)

uniform = 1 / (n_students - 1)
print(f"[Student Attention] uniform {uniform:.4f}, max mean {matrix.max():.4f}, median of per-student max {np.median(matrix.max(axis=1)):.4f}")

final_pref = data['pref_day'][-1]  # (ns, K)
norms = np.linalg.norm(final_pref, axis=1) + 1e-9


def cosine(a, b):
    return float(final_pref[a] @ final_pref[b] / (norms[a] * norms[b]))


top_sim, rand_sim = [], []
for s in range(n_students):
    if count_s[s] == 0:
        continue
    row = matrix[s].copy()
    row[s] = 0
    for t in np.argsort(row)[-5:]:
        top_sim.append(cosine(s, t))
    for t in rng.choice([j for j in range(n_students) if j != s], 5, replace=False):
        rand_sim.append(cosine(s, t))
print(f"[Preference similarity] top-5 attended {np.mean(top_sim):.3f} vs random 5 {np.mean(rand_sim):.3f}")

model_b1 = load_model("ModelB_seed1.pt", True, True)
_, _, attn_r1, _ = run(model_b1, test_idx)
matrix1 = np.zeros((n_students, n_students))
for k, i in enumerate(test_idx):
    matrix1[data['student'][i]] += attn_r1[k]
matrix1 = matrix1 / np.maximum(count_s, 1)[:, None]
off_diag = ~np.eye(n_students, dtype=bool)
corr = np.corrcoef(matrix[off_diag], matrix1[off_diag])[0, 1]
print(f"[Reproducibility] seed0 vs seed1 student attention correlation {corr:.3f}")


def shuffle_others(batch):
    perm = torch.randperm(batch['all_pref'].shape[0], device=device)
    batch['all_pref'] = batch['all_pref'][perm]
    batch['all_last'] = batch['all_last'][perm]


torch.manual_seed(0)
probs_shuffled, _, _, _ = run(model_b, test_idx, change=shuffle_others)
print(f"[Shuffle others] accuracy {(probs_shuffled.argmax(axis=1) == y).mean():.4f} (original {(probs_b.argmax(axis=1) == y).mean():.4f})")

class_names = load_class_names()


def class_name(c):
    return "none" if c == none else class_names[c]


pred = probs_a.argmax(axis=1)
right = np.where(pred == y)[0]
wrong = np.where(pred != y)[0]
for title, k in [("correct case", right[len(right) // 2]), ("wrong case", wrong[len(wrong) // 2])]:
    i = test_idx[k]
    top4 = np.argsort(probs_a[k])[::-1][:4]
    print(f"\n[{title}] student #{data['student'][i]}, day {data['day'][i]}, period {data['period'][i] + 1}, {WEEKDAY_NAMES[data['weekday'][i]]}")
    print("  recent 6 days:", [class_name(c) for c in data['seq_room'][i][-6:]])
    print(f"  top long-term room: {class_name(data['pref'][i].argmax())} ({data['pref'][i].max():.2f})")
    print(f"  actual: {class_name(y[k])} (prob {probs_a[k, y[k]]:.2f}) / predicted: {class_name(pred[k])} (prob {probs_a[k, pred[k]]:.2f})")
    print("  top-4 probs:", [(class_name(c), round(float(probs_a[k, c]), 2)) for c in top4])
