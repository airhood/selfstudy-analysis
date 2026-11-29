import json
import sys
import time
import numpy as np
import torch
from common import RESULT_DIR, evaluate, load_dataset, predict_probability, train_classifier
from model import SelfStudyDataset, SelfStudyModel

SEEDS = [0, 1, 2]
CONFIGS = {
    "P_only": (False, False),
    "ModelA": (True, False),
    "P_R": (False, True),
    "ModelB": (True, True)
}

print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}")
data = load_dataset()
n_classes = int(data['n_classes'])
n_students = data['pref_day'].shape[1]
test = data['split'] == 2
dataset = SelfStudyDataset(data)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

all_results = {}
for name, (enable_temporal, enable_relational) in CONFIGS.items():
    runs = []
    for seed in SEEDS:
        start = time.time()
        print(f"[{name}] seed: {seed}")
        torch.manual_seed(seed)
        model = SelfStudyModel(n_classes, n_students, enable_temporal=enable_temporal, enable_relational=enable_relational)
        model = train_classifier(model, dataset, data['split'], seed=seed)
        probs = predict_probability(model, dataset)
        result = evaluate(f"{name} seed {seed}", probs, data, test)
        runs.append(result)
        print(f"({time.time() - start:.0f}s)")
        np.save(RESULT_DIR / f"{name}_seed{seed}_probs.npy", probs)
        torch.save(model.state_dict(), RESULT_DIR / f"{name}_seed{seed}.pt")
    all_results[name] = runs

summary = {}
for name, runs in all_results.items():
    line = {}
    for metric in ["acc", "f1", "demand_mae"]:
        values = [r[metric] for r in runs]
        line[metric] = (float(np.mean(values)), float(np.std(values)))
    summary[name] = line
    print(f"{name:<8} Acc {line['acc'][0]:.4f} (std: {line['acc'][1]:.4f})"
          f"f1 {line['f1'][0]:.4f} (std: {line['f1'][1]:.4f})"
          f"MAE {line['demand_mae'][0]:.3f} (std: {line['demand_mae'][1]:.3f})")

with open(RESULT_DIR / "models_summary.json", 'w', encoding='utf-8') as f:
    json.dump({"seeds": SEEDS, "summary": summary, "runs": all_results}, f, ensure_ascii=False, indent=2)
