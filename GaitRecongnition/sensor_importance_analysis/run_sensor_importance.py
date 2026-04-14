"""
Train RandomForest on full parameter/imu_features_all.csv with per-subject 80/20 split.
Repeat SPLIT_SEEDS (10) times; average Gini importances across runs; export ranking + bar chart.
"""
from __future__ import annotations

import importlib.util
import json
import re
from datetime import datetime
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
FEATURE_CSV = ROOT / "parameter" / "imu_features_all.csv"

RF_KW = dict(n_estimators=300, random_state=42, n_jobs=-1)
N_SPLIT_REPEATS = 10
SPLIT_SEEDS = list(range(42, 42 + N_SPLIT_REPEATS))


def _safe_to_csv(df: pd.DataFrame, path: Path, **kwargs) -> Path:
    path = Path(path)
    try:
        df.to_csv(path, **kwargs)
        return path
    except PermissionError:
        alt = path.with_name(path.stem + "_unlocked" + path.suffix)
        df.to_csv(alt, **kwargs)
        print(f"WARNING: could not overwrite {path} (file in use). Wrote {alt}")
        return alt


def _load_mb():
    spec = importlib.util.spec_from_file_location(
        "run_baseline_ml", ROOT / "modelcompare" / "run_baseline_ml.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SENSOR_RE = re.compile(r"^([A-Z0-9]+)_acc_[xyz]__")

SENSOR_LOCATION_ZH = {
    "B42DA3": ("Pelvis", "骨盆（腰部）"),
    "B42DA2": ("Right femur (thigh)", "右大腿（股骨侧 IMU）"),
    "B42D4D": ("Left femur (thigh)", "左大腿（股骨侧 IMU）"),
    "B42DAE": ("Right tibia (shank)", "右小腿（胫骨侧 IMU）"),
    "B42D53": ("Left tibia (shank)", "左小腿（胫骨侧 IMU）"),
    "B42D48": ("Right foot", "右脚"),
    "B42D51": ("Left foot (raw B42D4E→B42D51 for subjects 01/02)", "左脚（被试01/02 原始列为 B42D4E，已统一为 B42D51）"),
    "gait_block": (
        "Gait-cycle statistics (peak timing, cadence, etc.)",
        "步态块：步态周期/步频/步数代理等（由代表传感器模长估计）",
    ),
    "phase_block": (
        "Inter-sensor phase (cross-correlation lag between two sensors)",
        "相位块：两传感器加速度模长互相关峰值时滞等",
    ),
    "agg_block": (
        "Sample-level aggregates over all accelerometer channels",
        "聚合块：全通道绝对值均值/标准差/RMS 等标量",
    ),
    "other": ("Unclassified column", "未归类"),
}


def column_group(name: str) -> str:
    m = SENSOR_RE.match(name)
    if m:
        return m.group(1)
    if name.startswith("gait__"):
        return "gait_block"
    if name.startswith("phase__"):
        return "phase_block"
    if name.startswith("agg__"):
        return "agg_block"
    return "other"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mb = _load_mb()
    df = pd.read_csv(FEATURE_CSV, encoding="utf-8-sig", low_memory=False)
    X, y, _ = mb.load_xy(df)
    feat_names = list(X.columns)
    n_feat = len(feat_names)

    imp_sum = np.zeros(n_feat, dtype=np.float64)
    train_accs: List[float] = []
    val_accs: List[float] = []

    for seed in SPLIT_SEEDS:
        train_idx, val_idx = mb.per_subject_train_val_indices(df, random_state=seed)
        X_tr, X_va = X.loc[train_idx], X.loc[val_idx]
        ys = pd.Series(y, index=X.index)
        y_tr, y_va = ys.loc[train_idx].to_numpy(), ys.loc[val_idx].to_numpy()

        clf = RandomForestClassifier(**RF_KW)
        clf.fit(X_tr, y_tr)
        train_accs.append(float(clf.score(X_tr, y_tr)))
        val_accs.append(float(clf.score(X_va, y_va)))
        imp_sum += clf.feature_importances_

    imp_mean = imp_sum / float(N_SPLIT_REPEATS)

    fi = pd.DataFrame({"feature_name": feat_names, "importance": imp_mean})
    fi = fi.sort_values("importance", ascending=False).reset_index(drop=True)
    fi_path = _safe_to_csv(fi, OUT_DIR / "feature_importances_full.csv", index=False)

    grp = fi.copy()
    grp["sensor_or_block"] = grp["feature_name"].map(column_group)
    sensor_sum = (
        grp.groupby("sensor_or_block", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    sensor_sum["rank"] = range(1, len(sensor_sum) + 1)
    sensor_path = _safe_to_csv(
        sensor_sum, OUT_DIR / "sensor_importance_ranking.csv", index=False
    )

    loc_en, loc_zh = zip(
        *[
            SENSOR_LOCATION_ZH.get(r["sensor_or_block"], SENSOR_LOCATION_ZH["other"])
            for _, r in sensor_sum.iterrows()
        ]
    )
    sensor_zh = sensor_sum.assign(
        location_en=list(loc_en), location_zh=list(loc_zh)
    )
    zh_path = _safe_to_csv(
        sensor_zh,
        OUT_DIR / "sensor_importance_ranking_with_zh.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(sensor_sum["sensor_or_block"][::-1], sensor_sum["importance"][::-1], color="steelblue")
    ax.set_xlabel("Sum of Gini importances (mean over split repeats)")
    ax.set_ylabel("Sensor / feature block")
    ax.set_title("Random Forest — mean aggregated importance by sensor")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sensor_importance_bar.png", dpi=150)
    plt.close()

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "feature_csv": str(FEATURE_CSV),
        "n_features": n_feat,
        "split_repeats": N_SPLIT_REPEATS,
        "split_seeds": SPLIT_SEEDS,
        "importance_note": "importance column = mean of RF.feature_importances_ over split repeats",
        "train_accuracy_mean": float(np.mean(train_accs)),
        "train_accuracy_std": float(np.std(train_accs, ddof=0)),
        "validation_accuracy_mean": float(np.mean(val_accs)),
        "validation_accuracy_std": float(np.std(val_accs, ddof=0)),
        "random_forest_params": RF_KW,
        "split": "per_subject_80_20 (same as modelcompare)",
        "imu_id_note": "Raw CSV may list left-foot IMU as B42D4E for subjects 01/02; extraction maps all to B42D51 — no B42D4E_* columns in feature table.",
        "outputs": {
            "feature_importances_full_csv": str(fi_path),
            "sensor_importance_ranking_csv": str(sensor_path),
            "sensor_importance_ranking_with_zh_csv": str(zh_path),
            "sensor_importance_bar_png": str(OUT_DIR / "sensor_importance_bar.png"),
        },
    }
    (OUT_DIR / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
