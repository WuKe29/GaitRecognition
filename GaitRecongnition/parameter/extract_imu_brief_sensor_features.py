"""
简要传感器级特征：7 个 IMU 各用 3 个标量（加速度模长 |a| 的 mean / std / rms）。
输出 imu_features_brief_sensors.csv，列顺序与 FEATURE_EXTRACTION_REPORT 中传感器列表一致。
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

DATASET_ROOT = Path(__file__).resolve().parent.parent / "dataset_csv"
OUTPUT_ROOT = Path(__file__).resolve().parent
OUTPUT_CSV = OUTPUT_ROOT / "imu_features_brief_sensors.csv"
OUTPUT_SUMMARY = OUTPUT_ROOT / "brief_sensor_feature_summary.json"

SENSOR_ID_MAP = {"B42D4E": "B42D51"}

# 与说明文档一致的 7 传感器顺序（pelvis → … → feet）
CANONICAL_SENSORS = [
    "B42DA3",
    "B42DA2",
    "B42D4D",
    "B42DAE",
    "B42D53",
    "B42D48",
    "B42D51",
]


def parse_subject_id(path: Path) -> int:
    for p in path.parts:
        if p.isdigit():
            return int(p)
    return -1


def parse_speed_tag(name: str) -> str:
    m = re.search(r"_(comf|fast|slow)_", name.lower())
    return m.group(1) if m else "unknown"


def parse_side(name: str) -> str:
    m = re.search(r"_(l|r)_", name.lower())
    return m.group(1) if m else "u"


def parse_trial_id(name: str) -> int:
    m = re.search(r"_(\d+)\.csv$", name.lower())
    return int(m.group(1)) if m else -1


def sensor_from_col(col: str) -> str:
    if "_acc_" in col:
        raw = col.split("_acc_")[0]
        return SENSOR_ID_MAP.get(raw, raw)
    return col


def estimate_fs(time_col: np.ndarray) -> float:
    if time_col.size < 2:
        return 0.0
    dt = np.diff(time_col)
    dt = dt[dt > 0]
    if dt.size == 0:
        return 0.0
    return float(1.0 / np.median(dt))


def read_imu_csv(path: Path) -> Tuple[List[str], np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = []
        for row in r:
            if len(row) != len(header):
                continue
            try:
                rows.append([float(v) for v in row])
            except Exception:
                continue
    return header, np.asarray(rows, dtype=np.float64)


def collect_imu_files(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*.csv") if "imu_extracted" in p.parts])


def extract_one(path: Path) -> Dict[str, float]:
    header, arr = read_imu_csv(path)
    if arr.size == 0:
        return {}

    time_idx = header.index("time") if "time" in header else 1
    time_col = arr[:, time_idx]
    fs = estimate_fs(time_col)

    ch_indices = [i for i, h in enumerate(header) if "_acc_" in h]
    if not ch_indices:
        return {}

    sensor_groups: Dict[str, Dict[str, np.ndarray]] = defaultdict(dict)
    for i in ch_indices:
        ch_name = header[i]
        sig = arr[:, i]
        sensor = sensor_from_col(ch_name)
        axis = ch_name.split("_acc_")[-1]
        sensor_groups[sensor][axis] = sig

    feat: Dict[str, float] = {
        "file_path": str(path),
        "subject_id": parse_subject_id(path),
        "speed_tag": parse_speed_tag(path.name),
        "side": parse_side(path.name),
        "trial_id": parse_trial_id(path.name),
        "n_samples": int(arr.shape[0]),
        "sampling_rate_hz": float(fs),
    }

    for sid in CANONICAL_SENSORS:
        axes = sensor_groups.get(sid, {})
        if all(ax in axes for ax in ("x", "y", "z")):
            mag = np.sqrt(axes["x"] ** 2 + axes["y"] ** 2 + axes["z"] ** 2)
            feat[f"{sid}_acc_mag__mean"] = float(np.mean(mag))
            feat[f"{sid}_acc_mag__std"] = float(np.std(mag))
            feat[f"{sid}_acc_mag__rms"] = float(np.sqrt(np.mean(mag**2)))
        else:
            feat[f"{sid}_acc_mag__mean"] = 0.0
            feat[f"{sid}_acc_mag__std"] = 0.0
            feat[f"{sid}_acc_mag__rms"] = 0.0

    return feat


def write_csv(rows: List[Dict], out: Path) -> List[str]:
    keys: set = set()
    for r in rows:
        keys.update(r.keys())
    prefix = [
        "file_path",
        "subject_id",
        "speed_tag",
        "side",
        "trial_id",
        "n_samples",
        "sampling_rate_hz",
    ]
    # 固定特征列顺序：按传感器 × mean/std/rms
    feature_cols: List[str] = []
    for sid in CANONICAL_SENSORS:
        for suf in ("mean", "std", "rms"):
            feature_cols.append(f"{sid}_acc_mag__{suf}")
    rest = sorted(k for k in keys if k not in prefix and k not in feature_cols)
    fieldnames = prefix + feature_cols + rest

    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return fieldnames


def main() -> None:
    t0 = datetime.now()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    files = collect_imu_files(DATASET_ROOT)
    rows: List[Dict] = []
    failed: List[str] = []
    for i, p in enumerate(files, 1):
        try:
            row = extract_one(p)
            if row:
                rows.append(row)
            else:
                failed.append(str(p))
        except Exception:
            failed.append(str(p))
        if i % 500 == 0:
            print(f"Processed {i}/{len(files)}")

    fieldnames = write_csv(rows, OUTPUT_CSV)
    elapsed = (datetime.now() - t0).total_seconds()
    summary = {
        "dataset_root": str(DATASET_ROOT),
        "output_csv": str(OUTPUT_CSV),
        "description": "每传感器 3 维：加速度模长 |a| 的 mean, std, rms；共 7*3=21 维",
        "sensors_order": CANONICAL_SENSORS,
        "total_imu_files": len(files),
        "success_rows": len(rows),
        "failed_files": len(failed),
        "feature_columns_total": len(fieldnames),
        "elapsed_seconds": elapsed,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "failed_file_examples": failed[:20],
    }
    OUTPUT_SUMMARY.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
