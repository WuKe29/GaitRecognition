"""
Select top-K features by mean RF importance (from sensor_importance_analysis), K=48.
Retrain RandomForest; repeat 10 per-subject splits, report mean±std on validation.
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
FEATURE_CSV = ROOT / "parameter" / "imu_features_all.csv"
IMPORTANCE_CSV = (
    ROOT / "sensor_importance_analysis" / "feature_importances_full.csv"
)

TARGET_K = 48
RF_KW = dict(n_estimators=300, random_state=42, n_jobs=-1)
N_SPLIT_REPEATS = 10
SPLIT_SEEDS = list(range(42, 42 + N_SPLIT_REPEATS))


def _load_mb():
    spec = importlib.util.spec_from_file_location(
        "run_baseline_ml", ROOT / "modelcompare" / "run_baseline_ml.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not IMPORTANCE_CSV.is_file():
        raise SystemExit(
            f"Run sensor_importance_analysis/run_sensor_importance.py first. Missing: {IMPORTANCE_CSV}"
        )

    mb = _load_mb()
    df = pd.read_csv(FEATURE_CSV, encoding="utf-8-sig", low_memory=False)
    X_full, y, _ = mb.load_xy(df)

    fi = pd.read_csv(IMPORTANCE_CSV)
    top = fi.nlargest(TARGET_K, "importance")
    selected = top["feature_name"].tolist()

    missing = [c for c in selected if c not in X_full.columns]
    if missing:
        raise SystemExit(f"Selected features not in data: {missing[:5]}...")

    X = X_full[selected]
    ys = pd.Series(y, index=X.index)
    tr0, va0 = mb.per_subject_train_val_indices(df, random_state=42)
    n_train_fixed, n_val_fixed = int(len(tr0)), int(len(va0))

    train_accs = []
    val_accs = []
    f1_macros = []
    f1_weighted = []

    for seed in SPLIT_SEEDS:
        train_idx, val_idx = mb.per_subject_train_val_indices(df, random_state=seed)
        X_tr, X_va = X.loc[train_idx], X.loc[val_idx]
        y_tr, y_va = ys.loc[train_idx].to_numpy(), ys.loc[val_idx].to_numpy()
        clf = RandomForestClassifier(**RF_KW)
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_va)
        train_accs.append(float(clf.score(X_tr, y_tr)))
        val_accs.append(float(accuracy_score(y_va, pred)))
        f1_macros.append(
            float(f1_score(y_va, pred, average="macro", zero_division=0))
        )
        f1_weighted.append(
            float(f1_score(y_va, pred, average="weighted", zero_division=0))
        )

    metrics = {
        "target_dimension": TARGET_K,
        "split_seeds": SPLIT_SEEDS,
        "train_accuracy_mean": float(np.mean(train_accs)),
        "train_accuracy_std": float(np.std(train_accs, ddof=0)),
        "validation_accuracy_mean": float(np.mean(val_accs)),
        "validation_accuracy_std": float(np.std(val_accs, ddof=0)),
        "validation_f1_macro_mean": float(np.mean(f1_macros)),
        "validation_f1_macro_std": float(np.std(f1_macros, ddof=0)),
        "validation_f1_weighted_mean": float(np.mean(f1_weighted)),
        "validation_f1_weighted_std": float(np.std(f1_weighted, ddof=0)),
        "n_train": n_train_fixed,
        "n_val": n_val_fixed,
        "n_classes": int(len(np.unique(y))),
    }

    sel_path = OUT_DIR / "selected_features_top48.json"
    sel_path.write_text(
        json.dumps(
            {
                "k": TARGET_K,
                "feature_names": selected,
                "importance_at_selection": top.set_index("feature_name")[
                    "importance"
                ].to_dict(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_importance_csv": str(IMPORTANCE_CSV),
        "full_feature_csv": str(FEATURE_CSV),
        "random_forest_params": RF_KW,
        "split": "per_subject_80_20 x 10 seeds",
        "metrics": metrics,
    }
    (OUT_DIR / "reduced_rf_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame([metrics]).to_csv(
        OUT_DIR / "reduced_rf_metrics.csv", index=False, encoding="utf-8-sig"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
