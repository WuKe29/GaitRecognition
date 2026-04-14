# GaitRecongnition

This folder contains a complete gait-identification workflow based on IMU data, including feature extraction, classical ML baselines, deep learning, feature reduction, sensor-level analysis, and interpretability.

## Project Goal

Identify subjects (`subject_id`) from walking IMU trials, and analyze:

- which models work best,
- which sensors/features are most informative,
- how robust results are across random splits and walking speeds.

---

## Folder Structure

- `parameter/`
  - `extract_imu_features.py`: builds the full feature table (`imu_features_all.csv`) from `imu_extracted` CSV trials.
  - `extract_imu_brief_sensor_features.py`: builds a compact 21-D feature table (`7 sensors × [|acc| mean, std, rms]`).
- `modelcompare/`
  - `run_baseline_ml.py`: multi-model baseline on full features, per-subject 80/20 split, repeated 10 seeds.
  - Outputs include: `baseline_results_table.csv`, `baseline_full_report.json`, `baseline_summary.txt`.
- `baseline/`
  - `run_brief_sensor_ml.py`: quick baseline on compact 21-D features.
- `sensor_importance_analysis/`
  - `run_sensor_importance.py`: Random Forest feature importance (MDI/Gini-based) averaged across 10 splits.
- `rf_reduced_48_features/`
  - `run_reduced_rf.py`: select top-48 features from averaged RF importance and retrain/evaluate RF.
- `model_interpretability_analysis/`
  - `run_interpretability.py`: permutation importance + optional SHAP on the 48-feature RF model.
- `sensor_combination_experiment/`
  - `run_sensor_combination_search.py`: exhaustive non-empty subsets of 7 sensors (127 combos), RF evaluation.
- `cross_speed_generalization/`
  - `run_cross_speed.py`: train/test across all speed combinations (`slow/comf/fast`), including same-speed controls.
- `deeplearningmethod/`
  - `train_eval_imu_cnn.py`: raw IMU 1D-CNN experiment, per-subject trial split 80/20, repeated 10 seeds.

---

## Data Assumptions

All scripts use paths relative to this folder (`ROOT = Path(__file__).resolve().parent.parent`), and most pipelines expect:

- `GaitRecongnition/dataset_csv/` to exist,
- trial CSV files under paths containing `imu_extracted`,
- `subject_id` parsed from directory names,
- speed parsed from file names (`slow`, `comf`, `fast`).

Sensor ID normalization is applied:

- left foot `B42D4E` (subjects 01/02 in raw data) is mapped to `B42D51`.

---

## Core Evaluation Protocol

- Split strategy: per-subject approximately `80% train / 20% validation(or test)`.
- Repeated split seeds: `42..51` (10 repeats) for most major experiments.
- Main reported metrics: `accuracy`, `f1_macro`, `f1_weighted` (mean ± std over repeats).

---

## Typical End-to-End Run Order

Run from inside `GaitRecongnition/`:

```text
py -3 -u parameter/extract_imu_features.py
py -3 -u parameter/extract_imu_brief_sensor_features.py

py -3 -u modelcompare/run_baseline_ml.py
py -3 -u baseline/run_brief_sensor_ml.py

py -3 -u sensor_importance_analysis/run_sensor_importance.py
py -3 -u rf_reduced_48_features/run_reduced_rf.py
py -3 -u model_interpretability_analysis/run_interpretability.py

py -3 -u sensor_combination_experiment/run_sensor_combination_search.py
py -3 -u cross_speed_generalization/run_cross_speed.py

py -3 -u deeplearningmethod/train_eval_imu_cnn.py
```

---

## Notes

- `modelcompare` intentionally omits RBF-SVM for runtime reasons on many-class repeated evaluation.
- Some modules use RF with 300 trees (analysis-focused), while `modelcompare` may use fewer trees for tractable full baseline sweeps.
- SHAP outputs are optional in interpretability (requires the `shap` package).

