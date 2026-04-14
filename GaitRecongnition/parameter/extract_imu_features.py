import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


DATASET_ROOT = Path(__file__).resolve().parent.parent / "dataset_csv"
OUTPUT_ROOT = Path(__file__).resolve().parent
OUTPUT_CSV = OUTPUT_ROOT / "imu_features_all.csv"
OUTPUT_SUMMARY_JSON = OUTPUT_ROOT / "feature_extraction_summary.json"

# Canonical sensor ID mapping from domain knowledge.
# left foot IMU uses B42D4E only for subjects 01/02; unify to B42D51.
SENSOR_ID_MAP = {
    "B42D4E": "B42D51",
}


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
    # example: B42DA3_acc_x -> B42DA3
    if "_acc_" in col:
        raw = col.split("_acc_")[0]
        return SENSOR_ID_MAP.get(raw, raw)
    return col


def zero_crossing_rate(x: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    s = np.sign(x)
    s[s == 0] = 1
    return float(np.mean(s[1:] != s[:-1]))


def peak_count(x: np.ndarray, min_distance: int = 3, threshold_std: float = 0.3) -> int:
    n = x.size
    if n < 3:
        return 0
    thr = float(np.mean(x) + threshold_std * np.std(x))
    peaks = []
    last = -10**9
    for i in range(1, n - 1):
        if x[i] > x[i - 1] and x[i] > x[i + 1] and x[i] > thr:
            if i - last >= min_distance:
                peaks.append(i)
                last = i
    return len(peaks)


def skewness(x: np.ndarray) -> float:
    mu = np.mean(x)
    sd = np.std(x)
    if sd < 1e-12:
        return 0.0
    z = (x - mu) / sd
    return float(np.mean(z**3))


def kurtosis_excess(x: np.ndarray) -> float:
    mu = np.mean(x)
    sd = np.std(x)
    if sd < 1e-12:
        return 0.0
    z = (x - mu) / sd
    return float(np.mean(z**4) - 3.0)


def spectral_features(x: np.ndarray, fs: float) -> Dict[str, float]:
    n = x.size
    if n < 4 or fs <= 0:
        return {
            "spec_centroid": 0.0,
            "dom_freq_hz": 0.0,
            "dom_freq_amp": 0.0,
            "band_energy_0_3": 0.0,
            "band_energy_3_10": 0.0,
            "band_energy_10_20": 0.0,
            "spec_entropy": 0.0,
        }
    x0 = x - np.mean(x)
    win = np.hanning(n)
    xf = np.fft.rfft(x0 * win)
    amp = np.abs(xf)
    power = amp**2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    if power.sum() < 1e-12:
        return {
            "spec_centroid": 0.0,
            "dom_freq_hz": 0.0,
            "dom_freq_amp": 0.0,
            "band_energy_0_3": 0.0,
            "band_energy_3_10": 0.0,
            "band_energy_10_20": 0.0,
            "spec_entropy": 0.0,
        }

    centroid = float(np.sum(freqs * power) / np.sum(power))
    dom_idx = int(np.argmax(amp[1:]) + 1) if amp.size > 1 else 0
    dom_freq = float(freqs[dom_idx])
    dom_amp = float(amp[dom_idx])

    def band_energy(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs < f_hi)
        return float(np.sum(power[m]))

    p = power / np.sum(power)
    ent = float(-np.sum(p * np.log(p + 1e-12)))

    return {
        "spec_centroid": centroid,
        "dom_freq_hz": dom_freq,
        "dom_freq_amp": dom_amp,
        "band_energy_0_3": band_energy(0.0, 3.0),
        "band_energy_3_10": band_energy(3.0, 10.0),
        "band_energy_10_20": band_energy(10.0, 20.0),
        "spec_entropy": ent,
    }


def estimate_fs(time_col: np.ndarray) -> float:
    if time_col.size < 2:
        return 0.0
    dt = np.diff(time_col)
    dt = dt[dt > 0]
    if dt.size == 0:
        return 0.0
    return float(1.0 / np.median(dt))


def gait_cycle_features(signal: np.ndarray, fs: float) -> Dict[str, float]:
    # Use peak intervals on one representative gait signal.
    n = signal.size
    if n < 5 or fs <= 0:
        return {
            "gait_peak_count": 0.0,
            "gait_cycle_mean_s": 0.0,
            "gait_cycle_std_s": 0.0,
            "step_frequency_hz": 0.0,
            "cadence_steps_per_min": 0.0,
            "step_time_cv": 0.0,
            "stride_proxy_amplitude": 0.0,
        }
    min_dist = max(3, int(0.25 * fs))
    thr = float(np.mean(signal) + 0.2 * np.std(signal))
    idx = []
    last = -10**9
    for i in range(1, n - 1):
        if signal[i] > signal[i - 1] and signal[i] > signal[i + 1] and signal[i] > thr:
            if i - last >= min_dist:
                idx.append(i)
                last = i
    if len(idx) < 2:
        return {
            "gait_peak_count": float(len(idx)),
            "gait_cycle_mean_s": 0.0,
            "gait_cycle_std_s": 0.0,
            "step_frequency_hz": 0.0,
            "cadence_steps_per_min": 0.0,
            "step_time_cv": 0.0,
            "stride_proxy_amplitude": float(np.max(signal) - np.min(signal)),
        }

    intervals = np.diff(np.array(idx)) / fs
    cycle_mean = float(np.mean(intervals))
    cycle_std = float(np.std(intervals))
    step_freq = float(1.0 / cycle_mean) if cycle_mean > 1e-12 else 0.0
    cadence = float(step_freq * 60.0)
    cv = float(cycle_std / cycle_mean) if cycle_mean > 1e-12 else 0.0
    return {
        "gait_peak_count": float(len(idx)),
        "gait_cycle_mean_s": cycle_mean,
        "gait_cycle_std_s": cycle_std,
        "step_frequency_hz": step_freq,
        "cadence_steps_per_min": cadence,
        "step_time_cv": cv,
        "stride_proxy_amplitude": float(np.max(signal) - np.min(signal)),
    }


def cross_corr_delay(x: np.ndarray, y: np.ndarray, fs: float) -> Dict[str, float]:
    n = min(x.size, y.size)
    if n < 5 or fs <= 0:
        return {"xcorr_peak_lag_samples": 0.0, "xcorr_peak_lag_s": 0.0, "xcorr_peak_value": 0.0}
    x0 = x[:n] - np.mean(x[:n])
    y0 = y[:n] - np.mean(y[:n])
    sx = np.std(x0)
    sy = np.std(y0)
    if sx < 1e-12 or sy < 1e-12:
        return {"xcorr_peak_lag_samples": 0.0, "xcorr_peak_lag_s": 0.0, "xcorr_peak_value": 0.0}
    x0 /= sx
    y0 /= sy
    c = np.correlate(x0, y0, mode="full") / n
    lags = np.arange(-n + 1, n)
    i = int(np.argmax(np.abs(c)))
    lag = int(lags[i])
    return {
        "xcorr_peak_lag_samples": float(lag),
        "xcorr_peak_lag_s": float(lag / fs),
        "xcorr_peak_value": float(c[i]),
    }


def basic_time_features(x: np.ndarray, fs: float) -> Dict[str, float]:
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    p10, p90 = np.percentile(x, [10, 90])
    area = float(np.sum(np.abs(x)) / fs) if fs > 0 else float(np.sum(np.abs(x)))
    rms = float(np.sqrt(np.mean(x**2)))
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "max": float(np.max(x)),
        "min": float(np.min(x)),
        "ptp": float(np.max(x) - np.min(x)),
        "rms": rms,
        "zcr": zero_crossing_rate(x),
        "peak_count": float(peak_count(x)),
        "skew": skewness(x),
        "kurtosis": kurtosis_excess(x),
        "q25": float(q25),
        "q50": float(q50),
        "q75": float(q75),
        "p10": float(p10),
        "p90": float(p90),
        "iqr": float(q75 - q25),
        "signal_area": area,
    }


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


def extract_one_file_features(path: Path) -> Dict[str, float]:
    header, arr = read_imu_csv(path)
    if arr.size == 0:
        return {}

    frame_idx = header.index("frame") if "frame" in header else 0
    time_idx = header.index("time") if "time" in header else 1
    time_col = arr[:, time_idx]
    fs = estimate_fs(time_col)

    # Channel columns: all acc channels
    ch_indices = [i for i, h in enumerate(header) if "_acc_" in h]
    if not ch_indices:
        return {}

    feat = {
        "file_path": str(path),
        "subject_id": parse_subject_id(path),
        "speed_tag": parse_speed_tag(path.name),
        "side": parse_side(path.name),
        "trial_id": parse_trial_id(path.name),
        "n_samples": int(arr.shape[0]),
        "sampling_rate_hz": float(fs),
    }

    # per-channel features
    sensor_groups = defaultdict(dict)  # sensor -> axis -> signal
    for i in ch_indices:
        ch_name = header[i]
        x = arr[:, i]
        sensor = sensor_from_col(ch_name)
        axis = ch_name.split("_acc_")[-1]
        canonical_ch_name = f"{sensor}_acc_{axis}"
        sensor_groups[sensor][axis] = x

        tf = basic_time_features(x, fs=fs)
        sf = spectral_features(x, fs=fs)
        for k, v in {**tf, **sf}.items():
            feat[f"{canonical_ch_name}__{k}"] = v

    # gait-specific from sensor resultant magnitude (if x/y/z available)
    resultant_by_sensor = {}
    for sensor, axes in sensor_groups.items():
        if all(ax in axes for ax in ["x", "y", "z"]):
            mag = np.sqrt(axes["x"] ** 2 + axes["y"] ** 2 + axes["z"] ** 2)
            resultant_by_sensor[sensor] = mag

    if resultant_by_sensor:
        # select representative sensor by largest variance
        rep_sensor = max(resultant_by_sensor.items(), key=lambda kv: np.var(kv[1]))[0]
        rep_sig = resultant_by_sensor[rep_sensor]
        gf = gait_cycle_features(rep_sig, fs=fs)
        for k, v in gf.items():
            feat[f"gait__{k}"] = v
        feat["gait__representative_sensor"] = rep_sensor

        # Extra gait indicators
        duration = arr.shape[0] / fs if fs > 0 else arr.shape[0]
        feat["gait__record_duration_s"] = float(duration)
        feat["gait__step_count_proxy"] = float(gf["gait_peak_count"])
        feat["gait__step_length_proxy"] = (
            float(duration / gf["gait_peak_count"]) if gf["gait_peak_count"] > 0 else 0.0
        )

        # Inter-sensor phase (cross-correlation delay)
        sensors_sorted = sorted(resultant_by_sensor.keys())
        if len(sensors_sorted) >= 2:
            s1, s2 = sensors_sorted[0], sensors_sorted[1]
            cc = cross_corr_delay(resultant_by_sensor[s1], resultant_by_sensor[s2], fs=fs)
            for k, v in cc.items():
                feat[f"phase__{k}"] = v
            feat["phase__sensor_pair"] = f"{s1}__{s2}"
        else:
            feat["phase__xcorr_peak_lag_samples"] = 0.0
            feat["phase__xcorr_peak_lag_s"] = 0.0
            feat["phase__xcorr_peak_value"] = 0.0
            feat["phase__sensor_pair"] = "NA"
    else:
        # fallback zeros
        for k in [
            "gait__gait_peak_count",
            "gait__gait_cycle_mean_s",
            "gait__gait_cycle_std_s",
            "gait__step_frequency_hz",
            "gait__cadence_steps_per_min",
            "gait__step_time_cv",
            "gait__stride_proxy_amplitude",
            "gait__record_duration_s",
            "gait__step_count_proxy",
            "gait__step_length_proxy",
            "phase__xcorr_peak_lag_samples",
            "phase__xcorr_peak_lag_s",
            "phase__xcorr_peak_value",
        ]:
            feat[k] = 0.0
        feat["gait__representative_sensor"] = "NA"
        feat["phase__sensor_pair"] = "NA"

    # Extra sample-level aggregate features (added)
    all_ch = arr[:, ch_indices]
    feat["agg__mean_abs_all_channels"] = float(np.mean(np.abs(all_ch)))
    feat["agg__std_all_channels"] = float(np.std(all_ch))
    feat["agg__rms_all_channels"] = float(np.sqrt(np.mean(all_ch**2)))

    return feat


def collect_imu_files(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*.csv") if "imu_extracted" in p.parts])


def write_csv(rows: List[Dict], out_csv: Path) -> List[str]:
    # gather all keys for a single unified CSV
    keys = set()
    for r in rows:
        keys.update(r.keys())
    ordered_prefix = [
        "file_path",
        "subject_id",
        "speed_tag",
        "side",
        "trial_id",
        "n_samples",
        "sampling_rate_hz",
    ]
    ordered_rest = sorted([k for k in keys if k not in ordered_prefix])
    fieldnames = ordered_prefix + ordered_rest

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return fieldnames


def main() -> None:
    t0 = datetime.now()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    files = collect_imu_files(DATASET_ROOT)
    print(f"IMU files found: {len(files)}")

    rows = []
    failed = []
    for i, p in enumerate(files, 1):
        try:
            feat = extract_one_file_features(p)
            if feat:
                rows.append(feat)
            else:
                failed.append(str(p))
        except Exception:
            failed.append(str(p))
        if i % 200 == 0:
            print(f"Processed {i}/{len(files)}")

    fieldnames = write_csv(rows, OUTPUT_CSV)
    elapsed = (datetime.now() - t0).total_seconds()
    summary = {
        "dataset_root": str(DATASET_ROOT),
        "output_csv": str(OUTPUT_CSV),
        "total_imu_files": len(files),
        "success_rows": len(rows),
        "failed_files": len(failed),
        "feature_columns_total": len(fieldnames),
        "elapsed_seconds": elapsed,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "failed_file_examples": failed[:20],
    }
    with OUTPUT_SUMMARY_JSON.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
