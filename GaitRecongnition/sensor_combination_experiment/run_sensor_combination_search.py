"""

Enumerate all non-empty subsets of the 7 IMU sensors; IMU-only acc features (no gait/phase/agg).

RandomForest; per-subject 80/20 split is repeated N_SPLIT_REPEATS times with different random_state,

then validation metrics are averaged (and std reported) to reduce split noise.

"""

from __future__ import annotations



import importlib.util

import itertools

import json

import re

from collections import defaultdict

from datetime import datetime

from pathlib import Path

from typing import Dict, FrozenSet, List, Set, Tuple



import numpy as np

import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, f1_score



ROOT = Path(__file__).resolve().parent.parent

OUT_DIR = Path(__file__).resolve().parent

FEATURE_CSV = ROOT / "parameter" / "imu_features_all.csv"



RF_KW = dict(n_estimators=300, random_state=42, n_jobs=-1)



# 10 次不同划分随机种子（仅影响 train/val 索引，RF 树随机性仍由 random_state=42 固定）

N_SPLIT_REPEATS = 10

SPLIT_SEEDS = list(range(42, 42 + N_SPLIT_REPEATS))



SENSORS: Tuple[str, ...] = (

    "B42DA3",

    "B42DA2",

    "B42D4D",

    "B42DAE",

    "B42D53",

    "B42D48",

    "B42D51",

)



SENSOR_COL_RE = re.compile(r"^([A-Z0-9]+)_acc_[xyz]__")





def _load_mb():

    spec = importlib.util.spec_from_file_location(

        "run_baseline_ml", ROOT / "modelcompare" / "run_baseline_ml.py"

    )

    mod = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(mod)

    return mod





def imu_only_columns(all_cols: List[str]) -> List[str]:

    out = []

    for c in all_cols:

        if c.startswith("gait__") or c.startswith("phase__") or c.startswith("agg__"):

            continue

        m = SENSOR_COL_RE.match(c)

        if m:

            out.append(c)

    return out





def columns_for_sensor_set(

    imu_cols: List[str], active: FrozenSet[str]

) -> List[str]:

    sel = []

    for c in imu_cols:

        m = SENSOR_COL_RE.match(c)

        if m and m.group(1) in active:

            sel.append(c)

    return sel





def main() -> None:

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mb = _load_mb()

    df = pd.read_csv(FEATURE_CSV, encoding="utf-8-sig", low_memory=False)

    X_full, y, _ = mb.load_xy(df)



    imu_cols = imu_only_columns(list(X_full.columns))

    if not imu_cols:

        raise SystemExit("No IMU-only columns found; check feature CSV.")



    ys = pd.Series(y, index=X_full.index)

    sensor_list = list(SENSORS)



    # sensor_key -> lists of metrics over seeds

    acc_runs: Dict[str, List[float]] = defaultdict(list)

    f1m_runs: Dict[str, List[float]] = defaultdict(list)

    f1w_runs: Dict[str, List[float]] = defaultdict(list)

    meta: Dict[str, Tuple[int, int]] = {}  # key -> (n_sensors, n_features)



    for si, seed in enumerate(SPLIT_SEEDS):

        train_idx, val_idx = mb.per_subject_train_val_indices(df, random_state=seed)

        y_tr = ys.loc[train_idx].to_numpy()

        y_va = ys.loc[val_idx].to_numpy()

        X_tr_full = X_full.loc[train_idx]

        X_va_full = X_full.loc[val_idx]



        for r in range(1, len(sensor_list) + 1):

            for combo in itertools.combinations(sensor_list, r):

                active: Set[str] = set(combo)

                cols = columns_for_sensor_set(imu_cols, frozenset(active))

                if not cols:

                    continue

                key = "+".join(sorted(active, key=sensor_list.index))

                X_tr = X_tr_full[cols]

                X_va = X_va_full[cols]

                clf = RandomForestClassifier(**RF_KW)

                clf.fit(X_tr, y_tr)

                pred = clf.predict(X_va)

                acc_runs[key].append(float(accuracy_score(y_va, pred)))

                f1m_runs[key].append(

                    float(f1_score(y_va, pred, average="macro", zero_division=0))

                )

                f1w_runs[key].append(

                    float(f1_score(y_va, pred, average="weighted", zero_division=0))

                )

                meta[key] = (len(active), len(cols))



        print(f"Finished split repeat {si + 1}/{N_SPLIT_REPEATS} (seed={seed})")



    rows = []

    for key in acc_runs:

        na = len(acc_runs[key])

        if na != N_SPLIT_REPEATS:

            raise RuntimeError(f"Incomplete repeats for {key}: {na}")

        ns, nf = meta[key]

        rows.append(

            {

                "sensors": key,

                "n_sensors": ns,

                "n_features": nf,

                "val_accuracy_mean": float(np.mean(acc_runs[key])),

                "val_accuracy_std": float(np.std(acc_runs[key], ddof=0)),

                "val_f1_macro_mean": float(np.mean(f1m_runs[key])),

                "val_f1_macro_std": float(np.std(f1m_runs[key], ddof=0)),

                "val_f1_weighted_mean": float(np.mean(f1w_runs[key])),

                "val_f1_weighted_std": float(np.std(f1w_runs[key], ddof=0)),

            }

        )



    res = pd.DataFrame(rows)

    res = res.sort_values(

        ["val_accuracy_mean", "val_f1_macro_mean", "n_features"],

        ascending=[False, False, True],

    ).reset_index(drop=True)

    res["rank"] = range(1, len(res) + 1)



    csv_path = OUT_DIR / "sensor_combination_results_mean10.csv"

    res.to_csv(csv_path, index=False, encoding="utf-8-sig")



    # 保留单次 seed=42 结果便于对照（可选）

    single_rows = []

    train_idx, val_idx = mb.per_subject_train_val_indices(df, random_state=42)

    y_tr = ys.loc[train_idx].to_numpy()

    y_va = ys.loc[val_idx].to_numpy()

    X_tr_full = X_full.loc[train_idx]

    X_va_full = X_full.loc[val_idx]

    for r in range(1, len(sensor_list) + 1):

        for combo in itertools.combinations(sensor_list, r):

            active = set(combo)

            cols = columns_for_sensor_set(imu_cols, frozenset(active))

            if not cols:

                continue

            X_tr, X_va = X_tr_full[cols], X_va_full[cols]

            clf = RandomForestClassifier(**RF_KW)

            clf.fit(X_tr, y_tr)

            pred = clf.predict(X_va)

            single_rows.append(

                {

                    "sensors": "+".join(sorted(active, key=sensor_list.index)),

                    "n_sensors": len(active),

                    "n_features": len(cols),

                    "val_accuracy": float(accuracy_score(y_va, pred)),

                    "val_f1_macro": float(f1_score(y_va, pred, average="macro", zero_division=0)),

                    "val_f1_weighted": float(

                        f1_score(y_va, pred, average="weighted", zero_division=0)

                    ),

                }

            )

    single = pd.DataFrame(single_rows).sort_values(

        ["val_accuracy", "val_f1_macro", "n_features"],

        ascending=[False, False, True],

    )

    single["rank"] = range(1, len(single) + 1)

    single.to_csv(

        OUT_DIR / "sensor_combination_results_single_seed42.csv",

        index=False,

        encoding="utf-8-sig",

    )



    best = res.iloc[0].to_dict()

    summary = {

        "generated_at": datetime.now().isoformat(timespec="seconds"),

        "feature_csv": str(FEATURE_CSV),

        "imu_only_feature_pool_size": len(imu_cols),

        "excluded_blocks": "gait__, phase__, agg__ (and non-acc columns)",

        "split": "per_subject_80_20",

        "split_repeats": N_SPLIT_REPEATS,

        "split_seeds": SPLIT_SEEDS,

        "note": "Metrics are mean/std over the above seeds; RF tree RNG fixed at 42.",

        "random_forest": RF_KW,

        "n_combinations_evaluated": len(res),

        "best_by_mean_accuracy": best,

        "top5_mean": res.head(5).to_dict(orient="records"),

    }

    (OUT_DIR / "sensor_combination_summary.json").write_text(

        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"

    )



    print(json.dumps(summary, indent=2, ensure_ascii=False))





if __name__ == "__main__":

    main()


