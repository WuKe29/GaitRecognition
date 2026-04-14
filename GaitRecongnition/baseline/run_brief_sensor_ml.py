"""
基于 parameter/imu_features_brief_sensors.csv（每传感器 3 维简要特征）的基线：
复用 modelcompare/run_baseline_ml.py 中的划分与 6 种分类器，
验证集划分：每个 subject_id 内约 80% / 20%。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURE_CSV = ROOT / "parameter" / "imu_features_brief_sensors.csv"
OUT_DIR = Path(__file__).resolve().parent


def _load_baseline_module():
    path = ROOT / "modelcompare" / "run_baseline_ml.py"
    spec = importlib.util.spec_from_file_location("run_baseline_ml", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not FEATURE_CSV.is_file():
        raise SystemExit(
            f"未找到简要特征表，请先运行: parameter/extract_imu_brief_sensor_features.py\n"
            f"期望文件: {FEATURE_CSV}"
        )

    mb = _load_baseline_module()
    df = pd.read_csv(FEATURE_CSV, encoding="utf-8-sig", low_memory=False)

    train_idx, val_idx = mb.per_subject_train_val_indices(df)
    X, y, _le = mb.load_xy(df)
    metrics = mb.evaluate_split(X, y, train_idx, val_idx)

    meta = {
        "experiment": "brief_21d_per_sensor_mag_mean_std_rms",
        "feature_csv": str(FEATURE_CSV),
        "n_rows": len(df),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_classes": int(len(pd.unique(df["subject_id"]))),
        "n_features": X.shape[1],
        "split": "per_subject_80_20",
        "feature_description": "7 sensors × (|acc| mean, std, rms)",
    }

    rows = []
    for model_name, m in metrics.items():
        rows.append(
            {
                "model": model_name,
                "accuracy": m["accuracy"],
                "f1_macro": m["f1_macro"],
                "f1_weighted": m["f1_weighted"],
                **{k: meta[k] for k in ("n_train", "n_val", "n_classes", "n_features")},
            }
        )
    table = pd.DataFrame(rows)
    table_path = OUT_DIR / "brief_sensor_baseline_results.csv"
    table.to_csv(table_path, index=False, encoding="utf-8-sig")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "meta": meta,
        "metrics": metrics,
    }
    json_path = OUT_DIR / "brief_sensor_baseline_report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"生成时间: {report['generated_at']}",
        f"特征: {meta['feature_description']}, n_features={meta['n_features']}",
        f"n_train={meta['n_train']} n_val={meta['n_val']}",
        "",
        "验证集指标:",
    ]
    for name, m in sorted(metrics.items(), key=lambda x: -x[1]["accuracy"]):
        lines.append(
            f"  {name}: acc={m['accuracy']:.6f} f1_macro={m['f1_macro']:.6f}"
        )
    (OUT_DIR / "brief_sensor_baseline_summary.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\n".join(lines))
    print(f"\n已写入: {table_path}\n已写入: {json_path}")


if __name__ == "__main__":
    main()
