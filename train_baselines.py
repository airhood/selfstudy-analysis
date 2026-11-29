import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from common import RESULT_DIR, evaluate, load_dataset, predict_probability, train_classifier

data = load_dataset()
n_classes = int(data['n_classes'])
none = int(data['none_id'])
test = data['split'] == 2
RESULT_DIR.mkdir(parents=True, exist_ok=True)
results = {}

probs = np.zeros((len(data['y']), n_classes))
for i in range(len(data['y'])):
    pref = data['pref'][i]
    best = pref.argmax() if pref.sum() > 0 else 0
    probs[i, best] = 1.0
results['baseline1'] = evaluate("baseline1", probs, data, test)
np.save(RESULT_DIR / "baseline1_probs.npy", probs)


def make_features(data, idx):
    # features : 장기 선택 비율, 교시별 선택 비율, 최근 20일 비율, 직전 장소, 요일, 교시
    rows = []
    for i in idx:
        recent = np.zeros(n_classes)
        for room in data['seq_room'][i]:
            if room != none:
                recent[room] += 1
        recent = recent / (recent.sum() if recent.sum() != 0 else 1)

        last = np.zeros(n_classes + 1)
        last[data['seq_room'][i][-1]] = 1

        weekday = np.zeros(7)
        weekday[data['weekday'][i]] = 1
        period = np.zeros(3)
        period[data['period'][i]] = 1
        rows.append(np.concat([data['pref'][i], data['pref_p'][i], recent, last, weekday, period]))
    return np.array(rows, dtype=np.float32)


# pre-compute
all_features = make_features(data, np.arange(len(data['y'])))
feature_tensor = torch.tensor(all_features)

dataset = TensorDataset(feature_tensor, torch.tensor(data['y']))

model = nn.Linear(all_features.shape[1], n_classes)
print("Logistic Regression Training")
model = train_classifier(model, dataset, data["split"], lr=0.01)
probs = predict_probability(model, dataset)
results["baseline2"] = evaluate("baseline2", probs, data, test)
np.save(RESULT_DIR / "baseline2_probs.npy", probs)

with open(RESULT_DIR / "baselines.json", 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, indent=4, ensure_ascii=False))
print("Saved: baselines.json")
