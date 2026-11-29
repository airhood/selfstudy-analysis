import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class SelfStudyDataset(Dataset):

    def __init__(self, data):
        self.pref = torch.tensor(data["pref"], dtype=torch.float32)
        self.pref_p = torch.tensor(data["pref_p"], dtype=torch.float32)
        self.seq_room = torch.tensor(data["seq_room"])
        self.seq_wd = torch.tensor(data["seq_wd"])
        self.weekday = torch.tensor(data["weekday"])
        self.period = torch.tensor(data["period"])
        self.student = torch.tensor(data["student"])
        self.day = torch.tensor(data["day"])
        self.y = torch.tensor(data["y"])
        self.pref_day = torch.tensor(data["pref_day"], dtype=torch.float32)  # (d, ns, K)
        self.last_day = torch.tensor(data["last_day"])  # (d, ns, 3)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        inputs = {
            "pref": self.pref[i],
            "pref_p": self.pref_p[i],
            "seq_room": self.seq_room[i],
            "seq_wd": self.seq_wd[i],
            "weekday": self.weekday[i],
            "period": self.period[i],
            "student": self.student[i],
            "all_pref": self.pref_day[self.day[i]],  # (ns, K)
            "all_last": self.last_day[self.day[i]],  # (ns, 3)
        }
        return inputs, self.y[i]


class SelfStudyModel(nn.Module):
    def __init__(self, n_classes, n_students, enable_temporal=True, enable_relational=True, dim=32):
        super().__init__()
        self.enable_temporal = enable_temporal
        self.enable_relational = enable_relational
        self.none_id = n_classes
        self.dim = dim

        # 공통 임베딩 (장소, 요일, 교시)
        self.room_emb = nn.Embedding(n_classes + 1, dim)
        self.weekday_emb = nn.Embedding(8, dim)  # 7 = padding
        self.period_emb = nn.Embedding(3, dim)

        # Personal Branch
        self.personal = nn.Sequential(nn.Linear(2 * n_classes, dim), nn.ReLU())

        # Temporal Branch (LSTM + Attention)
        if enable_temporal:
            self.lstm = nn.LSTM(dim, dim, batch_first=True)
            self.time_query = nn.Linear(dim, dim)

        # Relational Branch
        if enable_relational:
            self.other_pref = nn.Linear(n_classes, dim)
            self.rel_query = nn.Linear(dim, dim)

        # Gating
        n_branches = 1 + int(enable_temporal) + int(enable_relational)
        self.n_branches = n_branches
        self.gate = nn.Linear(dim * n_branches, n_branches)
        self.classifier = nn.Linear(dim, n_classes)

        self.attn_t = None
        self.attn_r = None
        self.gate_weights = None

    def forward(self, b):
        # query vector
        target = self.weekday_emb(b["weekday"]) + self.period_emb(b["period"])

        h_personal = self.personal(torch.cat([b["pref"], b["pref_p"]], dim=1))
        branches = [h_personal]

        if self.enable_temporal:
            x = self.room_emb(b["seq_room"]) + self.weekday_emb(b["seq_wd"])  # (B, L, dim)
            out, _ = self.lstm(x)  # (B, L, dim)
            query = self.time_query(target).unsqueeze(1)  # (B, 1, dim)
            scores = (out * query).sum(dim=2)  # (B, L)
            scores = scores.masked_fill(b["seq_room"] == self.none_id, -1e9)  # 기록 없는 날 제외
            attn = torch.softmax(scores, dim=1)
            h_time = (attn.unsqueeze(2) * out).sum(dim=1)
            self.attn_t = attn.detach()
            branches.append(h_time)

        if self.enable_relational:
            B = b["pref"].shape[0]
            rows = torch.arange(B, device=b["pref"].device)  # 배치 안의 샘플 번호
            last_room = b["all_last"][rows, :, b["period"]]  # (B, 학생수)
            state = self.other_pref(b["all_pref"]) + self.room_emb(last_room)  # (B, ns, dim)
            query = self.rel_query(h_personal + target).unsqueeze(1)  # (B, 1, dim)
            scores = (state * query).sum(dim=2) / np.sqrt(self.dim)  # (B, ns)
            # 자기 자신 제외
            self_mask = torch.zeros_like(scores, dtype=torch.bool)
            self_mask[rows, b["student"]] = True
            scores = scores.masked_fill(self_mask, -1e9)
            attn = torch.softmax(scores, dim=1)
            h_rel = (attn.unsqueeze(2) * state).sum(dim=1)
            self.attn_r = attn.detach()
            branches.append(h_rel)
        
        gate = torch.softmax(self.gate(torch.cat(branches, dim=1)), dim=1)  # (B, num branches)
        fused = sum(gate[:, k:k + 1] * branches[k] for k in range(len(branches)))
        self.gate_weights = gate.detach()
        return self.classifier(fused)
