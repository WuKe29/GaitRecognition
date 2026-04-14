"""
传统机器学习步态识别基线：使用 parameter/imu_features_all.csv，
按被试（subject_id）对样本做 80% 训练 / 20% 验证划分。
重复 SPLIT_SEEDS 共 10 次不同划分，对指标取均值与标准差后写入结果文件。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
FEATURE_CSV = ROOT / "parameter" / "imu_features_all.csv"
OUT_DIR = Path(__file__).resolve().parent

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLIT_REPEATS = 10
SPLIT_SEEDS = list(range(42, 42 + N_SPLIT_REPEATS))

# 非数值特征与元数据：不作为输入；subject_id 为标签
DROP_FROM_X = {
    "file_path",
    "subject_id",
    "speed_tag",
    "side",
    "trial_id",
    "n_samples",
    "sampling_rate_hz",
    "gait__representative_sensor",
    "phase__sensor_pair",
}


def load_xy(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray, LabelEncoder]:
    y_raw = df["subject_id"].astype(int)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    feat_cols = [c for c in df.columns if c not in DROP_FROM_X]
    X = df[feat_cols].copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X, y, le


def per_subject_train_val_indices(
    df: pd.DataFrame,
    subject_col: str = "subject_id",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """每个被试独立按比例划分；样本数 < 2 时全部进训练集。"""
    rng = np.random.RandomState(random_state)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for sid, g in df.groupby(subject_col, sort=False):
        idx = g.index.to_numpy()
        rng.shuffle(idx)
        n = len(idx)
        if n < 2:
            train_idx.extend(idx.tolist())
            continue
        n_test = max(1, int(round(n * test_size)))
        if n_test >= n:
            n_test = n - 1
        val_part = idx[:n_test]
        train_part = idx[n_test:]
        train_idx.extend(train_part.tolist())
        val_idx.extend(val_part.tolist())
    return np.array(train_idx, dtype=np.int64), np.array(val_idx, dtype=np.int64)


def build_models() -> Dict[str, object]:
    return {
        "logistic_l2": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000,
                        solver="lbfgs",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "linear_svc": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LinearSVC(max_iter=50000, random_state=RANDOM_STATE)),
            ]
        ),
        # svc_rbf omitted: RBF-SVM on ~47 classes x10 splits is prohibitively slow; use linear_svc / RF instead.
        "knn_5": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        # 300 树 × 10 划分 × 多实验耗时过长；基线对比用 150 树保持可比性且可完成全量重复
        "random_forest": RandomForestClassifier(
            n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def evaluate_split(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    X_tr, X_va = X.loc[train_idx], X.loc[val_idx]
    ys = pd.Series(y, index=X.index)
    y_tr, y_va = ys.loc[train_idx].to_numpy(), ys.loc[val_idx].to_numpy()
    results: Dict[str, Dict[str, float]] = {}
    for name, est in build_models().items():
        est.fit(X_tr, y_tr)
        pred = est.predict(X_va)
        results[name] = {
            "accuracy": float(accuracy_score(y_va, pred)),
            "f1_macro": float(f1_score(y_va, pred, average="macro", zero_division=0)),
            "f1_weighted": float(
                f1_score(y_va, pred, average="weighted", zero_division=0)
            ),
        }
    return results


def _agg_metrics(
    runs: List[Dict[str, Dict[str, float]]], model_names: List[str]
) -> Dict[str, Dict[str, float]]:
    out = {}
    for m in model_names:
        accs = [r[m]["accuracy"] for r in runs]
        f1s = [r[m]["f1_macro"] for r in runs]
        f1w = [r[m]["f1_weighted"] for r in runs]
        out[m] = {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=0)),
            "f1_macro_mean": float(np.mean(f1s)),
            "f1_macro_std": float(np.std(f1s, ddof=0)),
            "f1_weighted_mean": float(np.mean(f1w)),
            "f1_weighted_std": float(np.std(f1w, ddof=0)),
        }
    return out


def run_one_experiment_multi_seed(
    name: str,
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: np.ndarray,
    extra_meta: Optional[Dict] = None,
) -> Dict:
    meta_base = {
        "experiment": name,
        "n_rows": int(len(df)),
        "n_classes": int(len(np.unique(y))),
        "split": "per_subject_80_20",
        "test_size": TEST_SIZE,
        "split_seeds": SPLIT_SEEDS,
        "n_split_repeats": N_SPLIT_REPEATS,
        "n_features": int(X.shape[1]),
    }
    if extra_meta:
        meta_base.update(extra_meta)

    per_seed_meta = []
    all_runs: List[Dict[str, Dict[str, float]]] = []
    for seed in SPLIT_SEEDS:
        print(f"[{name}] split seed {seed} ...", flush=True)
        train_idx, val_idx = per_subject_train_val_indices(df, random_state=seed)
        m = evaluate_split(X, y, train_idx, val_idx)
        all_runs.append(m)
        per_seed_meta.append(
            {
                "seed": seed,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
            }
        )

    model_names = list(build_models().keys())
    agg = _agg_metrics(all_runs, model_names)
    meta_base["per_seed"] = per_seed_meta
    meta_base["n_train"] = per_seed_meta[0]["n_train"]
    meta_base["n_val"] = per_seed_meta[0]["n_val"]

    return {
        "meta": meta_base,
        "metrics_mean_std": agg,
        "metrics_per_seed": all_runs,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not FEATURE_CSV.is_file():
        raise SystemExit(f"未找到特征文件: {FEATURE_CSV}")

    df_all = pd.read_csv(FEATURE_CSV, encoding="utf-8-sig", low_memory=False)
    X, y, _ = load_xy(df_all)

    experiments: Dict[str, Dict] = {}

    experiments["all_speeds"] = run_one_experiment_multi_seed(
        "all_speeds", df_all, X, y
    )

    for speed in ("comf", "fast", "slow"):
        sub = df_all[df_all["speed_tag"].astype(str).str.lower() == speed]
        if sub.empty:
            continue
        Xs, ys, _ = load_xy(sub)
        experiments[f"speed_{speed}"] = run_one_experiment_multi_seed(
            f"speed_{speed}",
            sub,
            Xs,
            ys,
            extra_meta={"speed_filter": speed},
        )

    rows = []
    for exp_key, payload in experiments.items():
        meta = payload["meta"]
        exp_name = meta.get("experiment", exp_key)
        sf = meta.get("speed_filter", "all")
        for model_name, m in payload["metrics_mean_std"].items():
            rows.append(
                {
                    "experiment": exp_name,
                    "speed_filter": sf,
                    "model": model_name,
                    "accuracy_mean": m["accuracy_mean"],
                    "accuracy_std": m["accuracy_std"],
                    "f1_macro_mean": m["f1_macro_mean"],
                    "f1_macro_std": m["f1_macro_std"],
                    "f1_weighted_mean": m["f1_weighted_mean"],
                    "f1_weighted_std": m["f1_weighted_std"],
                    "n_train": meta["n_train"],
                    "n_val": meta["n_val"],
                    "n_classes": meta["n_classes"],
                }
            )

    table = pd.DataFrame(rows)
    table_path = OUT_DIR / "baseline_results_table.csv"
    table.to_csv(table_path, index=False, encoding="utf-8-sig")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "feature_csv": str(FEATURE_CSV),
        "split_rule": "每个 subject_id 内 80% 训练 / 20% 验证；重复 10 次不同 random_state 取指标均值±标准差",
        "split_seeds": SPLIT_SEEDS,
        "experiments": experiments,
    }
    json_path = OUT_DIR / "baseline_full_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    summary_lines = [
        f"生成时间: {report['generated_at']}",
        f"特征文件: {FEATURE_CSV}",
        f"划分重复: {N_SPLIT_REPEATS} 次, seeds={SPLIT_SEEDS}",
        "",
        "各实验验证集指标（accuracy_mean / f1_macro_mean，前 3 模型）:",
    ]
    for exp_key, payload in experiments.items():
        meta = payload["meta"]
        summary_lines.append(
            f"  [{exp_key}] n_val={meta['n_val']}"
        )
        ranked = sorted(
            payload["metrics_mean_std"].items(),
            key=lambda x: -x[1]["accuracy_mean"],
        )[:3]
        for model_name, m in ranked:
            summary_lines.append(
                f"    {model_name}: acc={m['accuracy_mean']:.4f}±{m['accuracy_std']:.4f} "
                f"f1_macro={m['f1_macro_mean']:.4f}±{m['f1_macro_std']:.4f}"
            )
    summary_path = OUT_DIR / "baseline_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"已写入: {table_path}")
    print(f"已写入: {json_path}")
    print(f"已写入: {summary_path}")


if __name__ == "__main__":
    main()
