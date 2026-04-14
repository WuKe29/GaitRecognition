"""
48-feature RandomForest interpretability: permutation importance + SHAP (optional).
Repeats SPLIT_SEEDS (10) train/val splits; averages permutation and SHAP tables.
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
FEATURE_CSV = ROOT / "parameter" / "imu_features_all.csv"
SELECTED_JSON = ROOT / "rf_reduced_48_features" / "selected_features_top48.json"

RF_KW = dict(n_estimators=300, random_state=42, n_jobs=-1)
N_SPLIT_REPEATS = 10
SPLIT_SEEDS = list(range(42, 42 + N_SPLIT_REPEATS))
VAL_SUBSAMPLE_CAP = 600
SHAP_SUBSAMPLE = 400


def _load_mb():
    spec = importlib.util.spec_from_file_location(
        "run_baseline_ml", ROOT / "modelcompare" / "run_baseline_ml.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _shap_mean_abs(sv) -> np.ndarray:
    if isinstance(sv, list):
        return np.mean(np.stack([np.abs(s) for s in sv], axis=0), axis=(0, 1))
    if isinstance(sv, np.ndarray) and sv.ndim == 3:
        return np.abs(sv).mean(axis=(0, 2))
    return np.abs(sv).mean(axis=0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not SELECTED_JSON.is_file():
        raise SystemExit(f"Missing {SELECTED_JSON}; run rf_reduced_48_features first.")

    selected = json.loads(SELECTED_JSON.read_text(encoding="utf-8"))["feature_names"]
    n_feat = len(selected)

    mb = _load_mb()
    df = pd.read_csv(FEATURE_CSV, encoding="utf-8-sig", low_memory=False)
    X_full, y, _ = mb.load_xy(df)
    X = X_full[selected]
    ys = pd.Series(y, index=X.index)

    perm_mean_acc = np.zeros(n_feat, dtype=np.float64)
    perm_std_acc = np.zeros(n_feat, dtype=np.float64)
    shap_sum = np.zeros(n_feat, dtype=np.float64)
    shap_runs = 0
    eval_rows = []

    shap_note = "SHAP not installed; pip install shap to generate shap plots."
    shap_files: list = []

    for seed in SPLIT_SEEDS:
        train_idx, val_idx = mb.per_subject_train_val_indices(df, random_state=seed)
        X_tr, X_va = X.loc[train_idx], X.loc[val_idx]
        y_tr, y_va = ys.loc[train_idx].to_numpy(), ys.loc[val_idx].to_numpy()

        rng = np.random.RandomState(seed)
        if len(val_idx) > VAL_SUBSAMPLE_CAP:
            pick = rng.choice(len(val_idx), size=VAL_SUBSAMPLE_CAP, replace=False)
            X_va_eval = X_va.iloc[pick]
            y_va_eval = y_va[pick]
        else:
            X_va_eval, y_va_eval = X_va, y_va
        eval_rows.append(len(X_va_eval))

        clf = RandomForestClassifier(**RF_KW)
        clf.fit(X_tr, y_tr)

        perm = permutation_importance(
            clf,
            X_va_eval,
            y_va_eval,
            n_repeats=15,
            random_state=seed,
            n_jobs=-1,
        )
        perm_mean_acc += perm.importances_mean
        perm_std_acc += perm.importances_std

        try:
            import shap  # type: ignore

            if len(X_va_eval) > SHAP_SUBSAMPLE:
                sidx = rng.choice(len(X_va_eval), size=SHAP_SUBSAMPLE, replace=False)
                X_shap = X_va_eval.iloc[sidx]
            else:
                X_shap = X_va_eval

            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(X_shap)
            shap_sum += _shap_mean_abs(sv)
            shap_runs += 1
            shap_note = "SHAP mean |value| averaged over split repeats."
            shap_files = [
                "shap_mean_abs_values.csv",
                "shap_mean_abs_bar_top25.png",
            ]
        except Exception as e:
            shap_note = f"SHAP skipped: {e}"

    perm_mean_acc /= N_SPLIT_REPEATS
    perm_std_acc /= N_SPLIT_REPEATS

    perm_df = pd.DataFrame(
        {
            "feature_name": selected,
            "permutation_importance_mean": perm_mean_acc,
            "permutation_importance_std": perm_std_acc,
        }
    ).sort_values("permutation_importance_mean", ascending=False)
    perm_df["rank"] = range(1, len(perm_df) + 1)
    perm_path = OUT_DIR / "permutation_importance_validation.csv"
    perm_df.to_csv(perm_path, index=False)

    fig, ax = plt.subplots(figsize=(9, 8))
    top = perm_df.head(25)
    ax.barh(
        top["feature_name"][::-1],
        top["permutation_importance_mean"][::-1],
        xerr=top["permutation_importance_std"][::-1],
    )
    ax.set_xlabel("Mean decrease in accuracy (permutation, mean over 10 splits)")
    ax.set_title("Top-25 permutation importance (48-feature RF)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "permutation_importance_top25.png", dpi=150)
    plt.close()

    if shap_runs > 0:
        mean_abs = shap_sum / float(shap_runs)
        shap_df = pd.DataFrame(
            {"feature_name": selected, "mean_abs_shap": mean_abs}
        ).sort_values("mean_abs_shap", ascending=False)
        shap_df["rank"] = range(1, len(shap_df) + 1)
        shap_df.to_csv(OUT_DIR / "shap_mean_abs_values.csv", index=False)

        top25 = shap_df.head(25)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(top25["feature_name"][::-1], top25["mean_abs_shap"][::-1], color="seagreen")
        ax.set_xlabel("Mean |SHAP| (mean over SHAP runs)")
        ax.set_title("Top-25 features by mean absolute SHAP value")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "shap_mean_abs_bar_top25.png", dpi=150)
        plt.close()

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "RandomForestClassifier",
        "params": RF_KW,
        "split_seeds": SPLIT_SEEDS,
        "n_features": n_feat,
        "validation_eval_rows_per_run": eval_rows,
        "permutation_importance_csv": str(perm_path),
        "shap_note": shap_note,
        "shap_output_files": shap_files,
    }
    (OUT_DIR / "interpretability_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
