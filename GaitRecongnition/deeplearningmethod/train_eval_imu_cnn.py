"""
Raw IMU 1D-CNN gait ID experiment (adapted from 529-3.23 train_eval_imu_grouped.py).
Per-subject 80% train / 20% test on trial files; 10 split seeds; aggregate mean±std.
No val set: best checkpoint by TRAIN accuracy (test never used during training selection).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "dataset_csv"
DEFAULT_OUT = Path(__file__).resolve().parent

SENSOR_ID_MAP = {"B42D4E": "B42D51"}
EXPECTED_CHANNELS = [
    "B42DA3_acc_x",
    "B42DA3_acc_y",
    "B42DA3_acc_z",
    "B42DA2_acc_x",
    "B42DA2_acc_y",
    "B42DA2_acc_z",
    "B42D4D_acc_x",
    "B42D4D_acc_y",
    "B42D4D_acc_z",
    "B42DAE_acc_x",
    "B42DAE_acc_y",
    "B42DAE_acc_z",
    "B42D53_acc_x",
    "B42D53_acc_y",
    "B42D53_acc_z",
    "B42D48_acc_x",
    "B42D48_acc_y",
    "B42D48_acc_z",
    "B42D51_acc_x",
    "B42D51_acc_y",
    "B42D51_acc_z",
]

N_SPLIT_SEEDS = 10
SPLIT_SEEDS = list(range(42, 42 + N_SPLIT_SEEDS))
TEST_SIZE = 0.2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_subject_id(path: Path) -> int:
    for part in path.parts:
        if part.isdigit():
            return int(part)
    raise ValueError(f"Cannot parse subject id from path: {path}")


def parse_speed_tag(filename: str) -> str:
    m = re.search(r"_(comf|fast|slow)_", filename.lower())
    return m.group(1) if m else "unknown"


def parse_side(filename: str) -> str:
    m = re.search(r"_(l|r)_", filename.lower())
    return m.group(1) if m else "u"


def parse_trial_group(filename: str) -> int:
    m = re.search(r"_(\d+)\.csv$", filename.lower())
    return int(m.group(1)) if m else -1


@dataclass
class SampleMeta:
    path: Path
    subject_id: int
    speed_tag: str
    side: str
    trial_group: int


def collect_imu_samples(dataset_root: Path) -> List[SampleMeta]:
    files = [p for p in dataset_root.rglob("*.csv") if "imu_extracted" in p.parts]
    if not files:
        raise FileNotFoundError(f"No IMU csv found under: {dataset_root}")
    metas = []
    for p in sorted(files):
        metas.append(
            SampleMeta(
                path=p,
                subject_id=parse_subject_id(p),
                speed_tag=parse_speed_tag(p.name),
                side=parse_side(p.name),
                trial_group=parse_trial_group(p.name),
            )
        )
    return metas


def read_imu_csv(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx_map: Dict[str, int] = {}
        for i, h in enumerate(header):
            if "_acc_" not in h:
                continue
            sid, axis = h.split("_acc_", 1)
            sid = SENSOR_ID_MAP.get(sid, sid)
            canon = f"{sid}_acc_{axis}"
            if canon not in idx_map:
                idx_map[canon] = i

        missing = [c for c in EXPECTED_CHANNELS if c not in idx_map]
        if missing:
            raise ValueError(f"Missing expected IMU channels in {path}: {missing[:3]}...")

        rows = []
        for row in reader:
            if len(row) < len(header):
                continue
            rows.append([float(row[idx_map[c]]) for c in EXPECTED_CHANNELS])
    if not rows:
        raise ValueError(f"Empty sequence in {path}")
    return np.asarray(rows, dtype=np.float32)


def resample_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
    t, c = seq.shape
    if t == target_len:
        return seq
    old_x = np.linspace(0.0, 1.0, t)
    new_x = np.linspace(0.0, 1.0, target_len)
    out = np.empty((target_len, c), dtype=np.float32)
    for i in range(c):
        out[:, i] = np.interp(new_x, old_x, seq[:, i])
    return out


class IMUDataset(Dataset):
    def __init__(self, samples: List[SampleMeta], label_to_idx: Dict[int, int], seq_len: int):
        self.samples = samples
        self.label_to_idx = label_to_idx
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        m = self.samples[idx]
        seq = read_imu_csv(m.path)
        seq = resample_sequence(seq, self.seq_len)
        mean = seq.mean(axis=0, keepdims=True)
        std = seq.std(axis=0, keepdims=True) + 1e-6
        seq = (seq - mean) / std
        x = torch.tensor(seq.T, dtype=torch.float32)
        y = torch.tensor(self.label_to_idx[m.subject_id], dtype=torch.long)
        return x, y


class IMUCNNClassifier(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).squeeze(-1)
        return self.fc(x)


def per_subject_train_test(
    samples: List[SampleMeta], test_size: float, seed: int
) -> Tuple[List[SampleMeta], List[SampleMeta]]:
    rng = random.Random(seed)
    by_subject: Dict[int, List[SampleMeta]] = defaultdict(list)
    for s in samples:
        by_subject[s.subject_id].append(s)

    train, test = [], []
    for sid in sorted(by_subject.keys()):
        lst = by_subject[sid][:]
        rng.shuffle(lst)
        n = len(lst)
        if n < 2:
            train.extend(lst)
            continue
        n_test = max(1, int(round(n * test_size)))
        if n_test >= n:
            n_test = n - 1
        test.extend(lst[:n_test])
        train.extend(lst[n_test:])
    return train, test


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1)
            preds.append(pred.cpu().numpy())
            trues.append(y.cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    acc = float(accuracy_score(y_true, y_pred))
    return acc, y_true, y_pred


def train_one_seed(
    all_samples: List[SampleMeta],
    label_to_idx: Dict[int, int],
    idx_to_label: Dict[int, int],
    num_classes: int,
    in_channels: int,
    seed: int,
    seq_len: int,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    num_workers: int,
    device: torch.device,
) -> Dict:
    set_seed(seed)
    train_s, test_s = per_subject_train_test(all_samples, TEST_SIZE, seed)

    train_ds = IMUDataset(train_s, label_to_idx, seq_len)
    test_ds = IMUDataset(test_s, label_to_idx, seq_len)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    model = IMUCNNClassifier(in_channels=in_channels, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_train_acc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            pred = torch.argmax(logits, dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
        train_acc = correct / max(total, 1)

        if train_acc > best_train_acc:
            best_train_acc = float(train_acc)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)

    test_acc, yt_true, yt_pred = evaluate(model, test_loader, device)
    report = classification_report(
        yt_true,
        yt_pred,
        labels=list(range(num_classes)),
        target_names=[str(idx_to_label[i]) for i in range(num_classes)],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(yt_true, yt_pred, labels=list(range(num_classes)))

    return {
        "seed": seed,
        "best_train_acc": best_train_acc,
        "test_acc": float(test_acc),
        "n_train_samples": len(train_s),
        "n_test_samples": len(test_s),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=str(DEFAULT_DATASET),
    )
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_samples = collect_imu_samples(dataset_root)
    all_subjects = sorted(set(s.subject_id for s in all_samples))
    label_to_idx = {sid: i for i, sid in enumerate(all_subjects)}
    idx_to_label = {i: sid for sid, i in label_to_idx.items()}
    num_classes = len(all_subjects)

    ex = read_imu_csv(all_samples[0].path)
    in_channels = ex.shape[1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_seed = []
    for seed in SPLIT_SEEDS:
        print(f"=== CNN split seed {seed} ===")
        r = train_one_seed(
            all_samples=all_samples,
            label_to_idx=label_to_idx,
            idx_to_label=idx_to_label,
            num_classes=num_classes,
            in_channels=in_channels,
            seed=seed,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            num_workers=args.num_workers,
            device=device,
        )
        per_seed.append(r)

    test_accs = [x["test_acc"] for x in per_seed]
    train_best = [x["best_train_acc"] for x in per_seed]

    aggregate = {
        "test_acc_mean": float(np.mean(test_accs)),
        "test_acc_std": float(np.std(test_accs, ddof=0)),
        "best_train_acc_mean": float(np.mean(train_best)),
        "best_train_acc_std": float(np.std(train_best, ddof=0)),
    }

    with (out_dir / "aggregate_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(aggregate, f, ensure_ascii=False, indent=2)
    with (out_dir / "per_seed_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(per_seed, f, ensure_ascii=False, indent=2)
    cfg = {
        "dataset_root": str(dataset_root),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_samples": len(all_samples),
        "n_classes": num_classes,
        "split": "per_subject_80_train_20_test",
        "test_size": TEST_SIZE,
        "split_seeds": SPLIT_SEEDS,
        "model": "IMUCNNClassifier",
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "checkpoint_rule": "best train accuracy (no val, no test leakage)",
        "aggregate": aggregate,
    }
    with (out_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    lines = [
        "# Raw IMU 1D-CNN — 最近一次运行摘要",
        "",
        "详细说明见同目录 **`REPORT.md`**（本文件由脚本自动生成覆盖，仅含当次数值）。",
        "",
        "## 设置",
        f"- 数据目录: `{dataset_root}`",
        f"- 样本数: {len(all_samples)}，类别数: {num_classes}",
        f"- 划分: 每名被试 trial 级 **80% 训练 / 20% 测试**，重复 **{N_SPLIT_SEEDS}** 次（seeds {SPLIT_SEEDS}）",
        f"- 模型: 1D CNN，`seq_len={args.seq_len}`，epochs={args.epochs}",
        "- 标准化: **样本内** z-score（无全局 scaler 泄露）",
        "- 早停/选模: 按 **训练集准确率** 保存最佳 epoch（验证集与测试集未参与选模）",
        "",
        "## 测试集结果（10 次平均）",
        "",
        "| 指标 | mean ± std |",
        "|------|------------|",
        f"| Test accuracy | **{aggregate['test_acc_mean']:.4f} ± {aggregate['test_acc_std']:.4f}** |",
        f"| Best train acc (epoch checkpoint) | {aggregate['best_train_acc_mean']:.4f} ± {aggregate['best_train_acc_std']:.4f} |",
        "",
        "## 输出文件",
        "- `aggregate_metrics.json`",
        "- `per_seed_metrics.json`",
        "- `run_config.json`",
        "",
    ]
    (out_dir / "REPORT_last_run.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(aggregate, indent=2, ensure_ascii=False))
    print(f"Saved under: {out_dir}")


if __name__ == "__main__":
    main()
