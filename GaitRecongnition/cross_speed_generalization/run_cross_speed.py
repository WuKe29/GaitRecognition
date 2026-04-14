"""
跨速度泛化：在 parameter/imu_features_all.csv 上，
对每种 (train_speed, test_speed) 组合按被试做 80% 训练 / 20% 测试（跨速时：训练端来自训练速度约 80%，测试端来自测试速度约 20%）。
重复 SPLIT_SEEDS 次取指标 mean±std。结果写入本目录。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURE_CSV = ROOT / "parameter" / "imu_features_all.csv"
OUT_DIR = Path(__file__).resolve().parent

N_SPLIT_REPEATS = 10
SPLIT_SEEDS = list(range(42, 42 + N_SPLIT_REPEATS))
TEST_SIZE = 0.2

# 与 readme / 特征表一致
SPEED_TAGS = ("slow", "comf", "fast")


def _load_baseline():
    path = ROOT / "modelcompare" / "run_baseline_ml.py"
    spec = importlib.util.spec_from_file_location("run_baseline_ml", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def per_subject_cross_speed_train_test(
    df: pd.DataFrame,
    train_speed: str,
    test_speed: str,
    test_size: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """每名被试：训练集仅含 train_speed 中约 80% trial；测试集仅含 test_speed 中约 20% trial。
    仅保留在两种速度下均有至少 1 条样本的被试。
    """
    rng = np.random.RandomState(random_state)
    st = df["speed_tag"].astype(str).str.lower()
    tr_s = train_speed.lower()
    te_s = test_speed.lower()

    train_rows: List[int] = []
    test_rows: List[int] = []

    for _sid, g in df.groupby("subject_id", sort=False):
        idx_tr = g.index[st.loc[g.index] == tr_s].to_numpy()
        idx_te = g.index[st.loc[g.index] == te_s].to_numpy()
        if len(idx_tr) < 1 or len(idx_te) < 1:
            continue

        rng.shuffle(idx_tr)
        rng.shuffle(idx_te)

        n_tr = len(idx_tr)
        n_te = len(idx_te)

        # 训练速度：约 80%（与 run_baseline_ml 中 val 取前 20% 对称）
        if n_tr < 2:
            train_part = idx_tr.tolist()
        else:
            n_hold = max(1, int(round(n_tr * test_size)))
            if n_hold >= n_tr:
                n_hold = n_tr - 1
            train_part = idx_tr[n_hold:].tolist()

        # 测试速度：约 20% 作为测试集
        if n_te < 2:
            test_part = idx_te.tolist()
        else:
            n_te_pick = max(1, int(round(n_te * test_size)))
            if n_te_pick >= n_te:
                n_te_pick = n_te - 1
            test_part = idx_te[:n_te_pick].tolist()

        train_rows.extend(train_part)
        test_rows.extend(test_part)

    return (
        np.array(train_rows, dtype=np.int64),
        np.array(test_rows, dtype=np.int64),
    )


def count_subjects_in_split(df: pd.DataFrame, train_speed: str, test_speed: str) -> int:
    """跨速组合下，同时有两种速度数据的被试数（与划分逻辑一致）。"""
    st = df["speed_tag"].astype(str).str.lower()
    tr_s, te_s = train_speed.lower(), test_speed.lower()
    n = 0
    for _sid, g in df.groupby("subject_id", sort=False):
        has_tr = (st.loc[g.index] == tr_s).any()
        has_te = (st.loc[g.index] == te_s).any()
        if has_tr and has_te:
            n += 1
    return n


def run_pair(
    mb,
    df_all: pd.DataFrame,
    X: pd.DataFrame,
    y: np.ndarray,
    train_speed: str,
    test_speed: str,
) -> Dict:
    name = f"train_{train_speed}__test_{test_speed}"
    same = train_speed == test_speed

    per_seed_metrics: List[Dict] = []
    for seed in SPLIT_SEEDS:
        if same:
            sub = df_all[
                df_all["speed_tag"].astype(str).str.lower() == train_speed.lower()
            ]
            train_idx, val_idx = mb.per_subject_train_val_indices(
                sub, random_state=seed
            )
            m = mb.evaluate_split(X, y, train_idx, val_idx)
            per_seed_metrics.append(
                {
                    "seed": seed,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(val_idx)),
                    "metrics": m,
                }
            )
        else:
            train_idx, test_idx = per_subject_cross_speed_train_test(
                df_all,
                train_speed,
                test_speed,
                TEST_SIZE,
                random_state=seed,
            )
            if len(train_idx) == 0 or len(test_idx) == 0:
                raise RuntimeError(f"{name}: empty train or test at seed {seed}")
            m = mb.evaluate_split(X, y, train_idx, test_idx)
            per_seed_metrics.append(
                {
                    "seed": seed,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "metrics": m,
                }
            )

    model_names = list(mb.build_models().keys())
    runs = [p["metrics"] for p in per_seed_metrics]
    agg = mb._agg_metrics(runs, model_names)

    meta = {
        "experiment": name,
        "train_speed": train_speed,
        "test_speed": test_speed,
        "same_speed": same,
        "split_rule": (
            "per_subject 80/20 within train_speed only"
            if same
            else "train: ~80% of train_speed trials per subject; test: ~20% of test_speed trials per subject; subjects must have both speeds"
        ),
        "test_size": TEST_SIZE,
        "split_seeds": SPLIT_SEEDS,
        "n_split_repeats": N_SPLIT_REPEATS,
        "n_features": int(X.shape[1]),
        "n_classes": int(len(np.unique(y))),
    }
    if not same:
        meta["n_subjects_with_both_speeds"] = count_subjects_in_split(
            df_all, train_speed, test_speed
        )
    meta["n_train_first_seed"] = per_seed_metrics[0]["n_train"]
    meta["n_test_first_seed"] = per_seed_metrics[0]["n_test"]

    return {
        "meta": meta,
        "metrics_mean_std": agg,
        "per_seed": per_seed_metrics,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not FEATURE_CSV.is_file():
        raise SystemExit(f"未找到特征文件: {FEATURE_CSV}")

    mb = _load_baseline()
    df_all = pd.read_csv(FEATURE_CSV, encoding="utf-8-sig", low_memory=False)
    X, y, _ = mb.load_xy(df_all)

    experiments: Dict[str, Dict] = {}
    for tr in SPEED_TAGS:
        for te in SPEED_TAGS:
            key = f"train_{tr}__test_{te}"
            print(f"=== {key} ===", flush=True)
            experiments[key] = run_pair(mb, df_all, X, y, tr, te)

    rows = []
    for exp_key, payload in experiments.items():
        meta = payload["meta"]
        for model_name, m in payload["metrics_mean_std"].items():
            rows.append(
                {
                    "train_speed": meta["train_speed"],
                    "test_speed": meta["test_speed"],
                    "same_speed": meta["same_speed"],
                    "model": model_name,
                    "accuracy_mean": m["accuracy_mean"],
                    "accuracy_std": m["accuracy_std"],
                    "f1_macro_mean": m["f1_macro_mean"],
                    "f1_macro_std": m["f1_macro_std"],
                    "f1_weighted_mean": m["f1_weighted_mean"],
                    "f1_weighted_std": m["f1_weighted_std"],
                    "n_train": meta.get("n_train_first_seed"),
                    "n_test": meta.get("n_test_first_seed"),
                    "n_classes": meta["n_classes"],
                    "n_subjects_both_speeds": (
                        meta["n_subjects_with_both_speeds"]
                        if not meta["same_speed"]
                        else ""
                    ),
                }
            )

    table = pd.DataFrame(rows)
    csv_path = OUT_DIR / "cross_speed_results_table.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "feature_csv": str(FEATURE_CSV),
        "speeds": list(SPEED_TAGS),
        "combinations": "3×3 (含同速对照与全部跨速组合)",
        "split": "训练 80% / 测试 20%（按被试；跨速时训练仅来自训练速度、测试仅来自测试速度）",
        "split_seeds": SPLIT_SEEDS,
        "experiments": experiments,
    }
    json_path = OUT_DIR / "cross_speed_full_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = [
        f"生成时间: {report['generated_at']}",
        f"特征文件: {FEATURE_CSV}",
        f"划分重复: {N_SPLIT_REPEATS} 次, seeds={SPLIT_SEEDS}",
        "",
        "各组合验证/测试集上 accuracy_mean 最高模型（此处只列 1 个；跨速时常为 linear_svc，同速时常为树模型）:",
    ]
    for exp_key, payload in experiments.items():
        meta = payload["meta"]
        lines.append(
            f"  [{exp_key}] train={meta['train_speed']} test={meta['test_speed']} "
            f"n_test(seed42)={meta['n_test_first_seed']}"
        )
        ranked = sorted(
            payload["metrics_mean_std"].items(),
            key=lambda x: -x[1]["accuracy_mean"],
        )[:1]
        for model_name, m in ranked:
            lines.append(
                f"    {model_name}: acc={m['accuracy_mean']:.4f}±{m['accuracy_std']:.4f}"
            )
    summary_path = OUT_DIR / "cross_speed_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    report_md = "\n".join(
        [
            "# 跨速度泛化实验",
            "",
            "## 设置",
            f"- 特征: `parameter/imu_features_all.csv`",
            f"- 速度标签: **slow / comf(舒适) / fast**",
            "- **同速** (train=test): 仅使用该速度样本，按被试 **80% 训练 / 20% 测试**（与 `modelcompare` 子集一致）。",
            "- **跨速** (train≠test): 每名被试仅在 **训练速度** 上取约 **80%** 作为训练集，在 **测试速度** 上取约 **20%** 作为测试集；仅保留两种速度下均有样本的被试。",
            f"- 每种组合重复 **{N_SPLIT_REPEATS}** 次划分（seeds {SPLIT_SEEDS}），报告 mean±std。",
            "- 分类器与 `modelcompare/run_baseline_ml.py` 中 `build_models()` 一致。",
            "",
            "## 输出文件",
            "- `cross_speed_results_table.csv`",
            "- `cross_speed_full_report.json`",
            "- `cross_speed_summary.txt`",
            "",
            "## 复现",
            "```text",
            "py -3 -u cross_speed_generalization/run_cross_speed.py",
            "```",
            "",
        ]
    )
    (OUT_DIR / "REPORT.md").write_text(report_md, encoding="utf-8")

    print(f"已写入: {csv_path}")
    print(f"已写入: {json_path}")
    print(f"已写入: {summary_path}")


if __name__ == "__main__":
    main()
