import csv
from pathlib import Path
import numpy as np
import matplotlib
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


PROCESSED = Path("data/processed")
PERIODS = [1, 2, 3]
SEED = 42


def setup_korean_font():
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "NanumSquareRound"
    matplotlib.rcParams["axes.unicode_minus"] = False


def load_applications():
    rows = []
    with (PROCESSED / "applications.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            period = int(r["period"])
            if period not in PERIODS:
                continue
            rows.append({
                "date": r["date"],
                "student_id": int(r["student_id"]),
                "period": period,
                "room_id": int(r["room_id"]),
            })
    return rows


def load_rooms():
    rooms = {}
    with (PROCESSED / "rooms.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rooms[int(r["room_id"])] = (r["name"], int(r["capacity"]))
    return rooms


def split_dates(dates):
    # train 70, val 15, test 15
    dates = sorted(dates)
    n = len(dates)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    return dates[:n_train], dates[n_train:n_train + n_val], dates[n_train + n_val:]


def load_class_names():
    rooms = load_rooms()
    names = []
    with (PROCESSED / "room_classes.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            names.append("기타" if r["room_id"] == "other" else rooms[int(r["room_id"])][0])
    return names


def make_confusion_matrix(y_true, y_pred, n_classes):
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    return matrix


def calc_accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())


def calc_f1(y_true, y_pred, n_classes):
    f1_list = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp + fp + fn == 0:
            continue
        f1_list.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1_list))


def calc_precision_recall(y_true, y_pred, n_classes):
    precisions, recalls = [], []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp + fp + fn == 0:
            continue
        precisions.append(tp / (tp + fp) if tp + fp > 0 else 0.0)
        recalls.append(tp / (tp + fn) if tp + fn > 0 else 0.0)
    return float(np.mean(precisions)), float(np.mean(recalls))


def calc_demand_mae(groups, probs, y_true, n_classes):
    errors = []
    for g in np.unique(groups):
        mask = groups == g
        predicted = probs[mask].sum(axis=0)
        actual = np.bincount(y_true[mask], minlength=n_classes)
        errors.extend(np.abs(predicted - actual))
    return float(np.mean(errors))


RESULT_DIR = Path("data/results")


def load_dataset():
    z = np.load(PROCESSED / "dataset.npz")
    return {k: z[k] for k in z.files}


def evaluate(name, probs, data, mask):
    n_classes = int(data["n_classes"])
    y = data["y"][mask]
    p = probs[mask]
    pred = p.argmax(axis=1)
    groups = data["day"][mask] * 3 + data["period"][mask]
    precision, recall = calc_precision_recall(y, pred, n_classes)
    result = {
        "acc": calc_accuracy(y, pred),
        "precision": precision,
        "recall": recall,
        "f1": calc_f1(y, pred, n_classes),
        "demand_mae": calc_demand_mae(groups, p, y, n_classes),
    }
    print(f"{name:<28} Acc {result['acc']:.4f}  Prec {result['precision']:.4f}  Recall {result['recall']:.4f}  F1 {result['f1']:.4f}  DemandMAE {result['demand_mae']:.3f}")
    return result


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(batch, device):
    if isinstance(batch, dict):
        return {k: v.to(device) for k, v in batch.items()}
    return batch.to(device)


def train_classifier(model, dataset, split, epochs=40, lr=0.003, batch_size=256, patience=6, seed=SEED):
    torch.manual_seed(seed)
    device = get_device()
    model.to(device)
    train_idx = np.where(split == 0)[0]
    val_idx = np.where(split == 1)[0]
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=1024)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    best_loss, best_state, bad = 1e9, None, 0
    for epoch in tqdm(range(epochs), desc="Epochs"):
        model.train()
        for x, y in train_loader:
            logits = model(to_device(x, device))
            loss = F.cross_entropy(logits, y.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(to_device(x, device))
                val_loss += F.cross_entropy(logits, y.to(device), reduction="sum").item()
        val_loss /= len(val_idx)
        if val_loss < best_loss:
            best_loss, bad = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    print(f"  학습 종료: {epoch + 1} epoch, 최고 검증 손실 {best_loss:.4f}")
    return model


def predict_probability(model, dataset):
    device = get_device()
    model.to(device)
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in DataLoader(dataset, batch_size=1024):
            logits = model(to_device(x, device))
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out)
