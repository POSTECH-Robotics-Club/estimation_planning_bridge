#!/usr/bin/env python3
"""Held-out test evaluator for the six-state affine Kalman-filter baseline.

Purpose
-------
Evaluate only the episodes held out during nominal-dynamics identification.
The evaluator reports posterior state RMSE, NIS/NEES consistency, and 95%
coverage over four regions:

    overall   : every post-warmup test sample
    onset     : 0--50 ms after the latest command change
    recovery  : 50--100 ms after the latest command change
    steady    : more than 100 ms after the latest command change

The default baseline matches the requested setup:

    model          : nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz
    estimator      : six-state affine KF
    warmup         : 50 steps
    Q4 scale       : 1.0
    control input  : actuator_torque_sum_nm
    alignment      : end-row

Data-leakage rule
-----------------
The affine four-state dynamics are loaded from the identified model. The two
augmented-state process terms (gyro-bias and slip AR(1) statistics) are fitted
using TRAIN episodes only, never the held-out test episodes.

Split discovery
---------------
Preferred:
    identification_report.json contains
        "split_episodes": {"train": [...], "val": [...], "test": [...]}

Compatibility with the current fit_nominal_dynamics.py:
    its report stores split counts but not episode IDs. In that case this script
    reconstructs the deterministic episode split and verifies the reconstructed
    test IDs against the sibling one_step_test_predictions.csv file. It refuses
    to continue when that verification fails.

Typical command
---------------
python3 scripts/evaluate_affine_kf_heldout_test.py \
  --identification-report \
    models/nominal_dynamics_torque_aligned_v002/identification_report.json \
  --model \
    models/nominal_dynamics_torque_aligned_v002/nominal_dynamics.npz \
  --out-dir runs/kf_affine_heldout_test_v002 \
  --warmup-steps 50 \
  --q-scale 1.0 \
  --control-column actuator_torque_sum_nm \
  --control-alignment end-row

Outputs
-------
    heldout_test_replay.csv
    heldout_test_metrics.json
    window_state_metrics.csv
    window_consistency_metrics.csv
    episode_state_metrics.csv
    split_manifest_used.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

try:
    import replay_affine_kf_torque_v1 as base
except ImportError as exc:  # pragma: no cover - depends on repository layout
    raise RuntimeError(
        "Place this file in the same scripts/ directory as "
        "replay_affine_kf_torque_v1.py, or add that directory to PYTHONPATH."
    ) from exc


WINDOW_ORDER = ("overall", "onset_0_50_ms", "recovery_50_100_ms", "steady_after_100_ms")


def comma_list(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def json_scalar(value: Any) -> int | float | str | bool | None:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def resolve_input_path(raw: str | Path, report_path: Path) -> Path:
    """Resolve a CSV path saved in an identification report.

    Relative paths are first interpreted from the current working directory,
    because fit_nominal_dynamics.py is normally run from the repository root.
    The report directory is used as a secondary fallback.
    """
    path = Path(raw).expanduser()
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, report_path.parent / path]
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.exists():
            return candidate
    tried = "\n".join(f"  - {candidate.resolve()}" for candidate in candidates)
    raise FileNotFoundError(f"Could not resolve input CSV {raw!r}. Tried:\n{tried}")


def load_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Identification report not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("identification_report.json must contain a JSON object.")
    return payload


def load_identification_csvs(paths: Sequence[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for file_id, path in enumerate(paths):
        frame = pd.read_csv(path)
        if "episode" not in frame.columns:
            frame["episode"] = 0
        frame["_source_file"] = str(path)
        frame["_file_id"] = int(file_id)
        frame["_episode_original"] = frame["episode"]
        frame["_episode_global"] = frame["episode"].astype(str).map(
            lambda value, fid=file_id: f"file{fid}:ep{value}"
        )
        # The imported replay helpers group by the column named 'episode'.
        # Use globally unique IDs so episodes from different CSVs cannot merge.
        frame["episode"] = frame["_episode_global"]
        frames.append(frame)
    if not frames:
        raise ValueError("No dataset CSVs were supplied.")
    return pd.concat(frames, ignore_index=True, sort=False)


def normalize_episode_ids(values: Iterable[Any], n_files: int) -> list[str]:
    normalized: list[str] = []
    for value in values:
        text = str(value)
        if text.startswith("file") and ":ep" in text:
            normalized.append(text)
        elif n_files == 1:
            normalized.append(f"file0:ep{text}")
        else:
            raise ValueError(
                "A split manifest used raw episode IDs with multiple input CSVs. "
                "Use globally unique IDs such as 'file1:ep3'."
            )
    return normalized


def deterministic_episode_split(
    episode_ids_in_order: Sequence[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[str]]:
    """Reproduce fit_nominal_dynamics.py::split_dataframe for episode splits."""
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0):
        raise ValueError("val_ratio and test_ratio must be in [0,1).")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1.")

    episodes = np.asarray(list(episode_ids_in_order), dtype=object)
    if len(episodes) < 3:
        raise ValueError(
            "The identification used fewer than three episodes, so it likely used "
            "a chronological within-episode split. A held-out episode evaluation "
            "cannot be reconstructed from episode IDs."
        )

    shuffled = episodes.copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
    n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
    while n_test + n_val >= n:
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1
        else:
            break

    return {
        "test": [str(item) for item in shuffled[:n_test]],
        "val": [str(item) for item in shuffled[n_test : n_test + n_val]],
        "train": [str(item) for item in shuffled[n_test + n_val :]],
    }


def split_from_report_or_verified_reconstruction(
    report: dict[str, Any],
    report_path: Path,
    all_df: pd.DataFrame,
    n_files: int,
    split_seed: int,
    val_ratio: float,
    test_ratio: float,
    allow_unverified: bool,
) -> tuple[dict[str, list[str]], str]:
    manifest = report.get("split_episodes")
    if isinstance(manifest, dict):
        val_values = manifest.get("val", manifest.get("validation", []))
        split = {
            "train": normalize_episode_ids(manifest.get("train", []), n_files),
            "val": normalize_episode_ids(val_values, n_files),
            "test": normalize_episode_ids(manifest.get("test", []), n_files),
        }
        if not split["train"] or not split["test"]:
            raise ValueError("split_episodes must contain non-empty train and test lists.")
        return split, "identification_report.split_episodes"

    split_params = report.get("split_parameters", {})
    if isinstance(split_params, dict):
        split_seed = int(split_params.get("seed", split_seed))
        val_ratio = float(split_params.get("val_ratio", val_ratio))
        test_ratio = float(split_params.get("test_ratio", test_ratio))

    episode_ids = all_df["_episode_global"].drop_duplicates().astype(str).tolist()
    reconstructed = deterministic_episode_split(
        episode_ids,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=split_seed,
    )

    companion = report_path.parent / "one_step_test_predictions.csv"
    if companion.exists():
        test_predictions = pd.read_csv(companion, usecols=["episode"])
        recorded_test = set(test_predictions["episode"].astype(str).unique().tolist())
        reconstructed_test = set(reconstructed["test"])
        if reconstructed_test != recorded_test:
            only_reconstructed = sorted(reconstructed_test - recorded_test)
            only_recorded = sorted(recorded_test - reconstructed_test)
            raise ValueError(
                "Reconstructed split does not match one_step_test_predictions.csv. "
                "The split seed/ratios or the set of episodes differs from identification.\n"
                f"Only reconstructed: {only_reconstructed}\n"
                f"Only recorded: {only_recorded}\n"
                "Pass the original --split-seed/--val-ratio/--test-ratio, or rerun "
                "identification after saving split_episodes in the report."
            )
        return reconstructed, "deterministic reconstruction verified by one_step_test_predictions.csv"

    if not allow_unverified:
        raise ValueError(
            "The report has no split_episodes and the sibling "
            "one_step_test_predictions.csv is missing, so the reconstructed split "
            "cannot be verified. Use --allow-unverified-split only when the original "
            "seed and ratios are known exactly."
        )
    return reconstructed, "unverified deterministic reconstruction"


def interval_start_times(group: pd.DataFrame) -> np.ndarray:
    if "interval_start_time_s" in group.columns:
        starts = group["interval_start_time_s"].to_numpy(dtype=float)
        if np.isfinite(starts).all():
            return starts

    times = group["time_s"].to_numpy(dtype=float)
    if "control_dt_s" in group.columns:
        dt = group["control_dt_s"].to_numpy(dtype=float)
        valid = np.isfinite(dt) & (dt > 0.0)
        if valid.all():
            return times - dt

    positive_dt = np.diff(times)
    positive_dt = positive_dt[np.isfinite(positive_dt) & (positive_dt > 0.0)]
    if len(positive_dt) == 0:
        raise ValueError("Could not infer interval start times for command-window labeling.")
    dt = float(np.median(positive_dt))
    return times - dt


def command_phase_labels(
    group: pd.DataFrame,
    command_columns: Sequence[str],
    command_tolerance: float,
    onset_end_s: float,
    recovery_end_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return phase, elapsed-since-onset, and command-change arrays."""
    commands = group[list(command_columns)].to_numpy(dtype=float)
    if not np.isfinite(commands).all():
        raise ValueError(f"Command columns contain NaN/Inf: {list(command_columns)}")

    starts = interval_start_times(group)
    end_times = group["time_s"].to_numpy(dtype=float)
    phases = np.empty(len(group), dtype=object)
    elapsed = np.empty(len(group), dtype=float)
    changed = np.zeros(len(group), dtype=np.int64)

    # Treat the beginning of an episode as the first command onset. After a
    # 50-step warmup this naturally falls into the steady region.
    last_onset_start = float(starts[0])
    for i in range(len(group)):
        if i > 0 and np.any(np.abs(commands[i] - commands[i - 1]) > command_tolerance):
            changed[i] = 1
            last_onset_start = float(starts[i])

        elapsed_i = max(0.0, float(end_times[i] - last_onset_start))
        elapsed[i] = elapsed_i
        # Include the sample ending exactly at 50 ms in onset, and exactly at
        # 100 ms in recovery. At 200 Hz this gives 10 samples in each region.
        if elapsed_i <= onset_end_s + 1.0e-12:
            phases[i] = "onset_0_50_ms"
        elif elapsed_i <= recovery_end_s + 1.0e-12:
            phases[i] = "recovery_50_100_ms"
        else:
            phases[i] = "steady_after_100_ms"

    return phases, elapsed, changed


def finite_array(series: pd.Series) -> np.ndarray:
    values = series.to_numpy(dtype=float)
    return values[np.isfinite(values)]


def chi_square_bounds(probability: float, dof: int) -> dict[str, float] | None:
    try:
        from scipy.stats import chi2
    except ImportError:  # pragma: no cover - SciPy is already a project dependency
        return None
    tail = 0.5 * (1.0 - probability)
    return {
        "central_lower": float(chi2.ppf(tail, dof)),
        "central_upper": float(chi2.ppf(1.0 - tail, dof)),
        "upper_coverage_threshold": float(chi2.ppf(probability, dof)),
    }


def state_metrics(frame: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    result: dict[str, dict[str, float | int | None]] = {}
    z95 = 1.959963984540054
    for name in base.STATE_NAMES:
        error = frame[f"error_{name}"].to_numpy(dtype=float)
        variance = frame[f"kf_var_{name}"].to_numpy(dtype=float)
        finite = np.isfinite(error) & np.isfinite(variance) & (variance >= 0.0)
        error = error[finite]
        variance = variance[finite]
        if len(error) == 0:
            result[name] = {
                "n_samples": 0,
                "rmse": None,
                "mae": None,
                "bias": None,
                "max_abs_error": None,
                "marginal_95_coverage": None,
            }
            continue
        sigma = np.sqrt(variance)
        result[name] = {
            "n_samples": int(len(error)),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(np.abs(error))),
            "bias": float(np.mean(error)),
            "max_abs_error": float(np.max(np.abs(error))),
            "marginal_95_coverage": float(np.mean(np.abs(error) <= z95 * sigma)),
        }
    return result


def consistency_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    nis = finite_array(frame["nis"])
    nees = finite_array(frame["nees"])
    nll = finite_array(frame["innovation_nll"])
    nis_bounds = chi_square_bounds(0.95, 4)
    nees_bounds = chi_square_bounds(0.95, 6)

    out: dict[str, Any] = {
        "n_rows": int(len(frame)),
        "nis_count": int(len(nis)),
        "nees_count": int(len(nees)),
        "nis_mean": float(np.mean(nis)) if len(nis) else None,
        "nees_mean": float(np.mean(nees)) if len(nees) else None,
        "innovation_nll_mean": float(np.mean(nll)) if len(nll) else None,
        "expected_nis_mean": 4.0,
        "expected_nees_mean": 6.0,
        "nis_95_bounds": nis_bounds,
        "nees_95_bounds": nees_bounds,
    }

    if nis_bounds is not None and len(nis):
        out["nis_fraction_inside_central_95"] = float(
            np.mean(
                (nis >= nis_bounds["central_lower"])
                & (nis <= nis_bounds["central_upper"])
            )
        )
        out["innovation_joint_95_coverage"] = float(
            np.mean(nis <= nis_bounds["upper_coverage_threshold"])
        )
    else:
        out["nis_fraction_inside_central_95"] = None
        out["innovation_joint_95_coverage"] = None

    if nees_bounds is not None and len(nees):
        out["nees_fraction_inside_central_95"] = float(
            np.mean(
                (nees >= nees_bounds["central_lower"])
                & (nees <= nees_bounds["central_upper"])
            )
        )
        out["state_joint_95_coverage"] = float(
            np.mean(nees <= nees_bounds["upper_coverage_threshold"])
        )
    else:
        out["nees_fraction_inside_central_95"] = None
        out["state_joint_95_coverage"] = None

    return out


def summarize_windows(eval_df: pd.DataFrame) -> dict[str, Any]:
    windows: dict[str, Any] = {}
    for window in WINDOW_ORDER:
        subset = eval_df if window == "overall" else eval_df[eval_df["command_phase"] == window]
        windows[window] = {
            "state_metrics": state_metrics(subset),
            "consistency": consistency_metrics(subset),
            "episodes_with_samples": int(subset["episode"].nunique()) if len(subset) else 0,
        }
    return windows


def flatten_window_state_metrics(windows: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for window in WINDOW_ORDER:
        for state, values in windows[window]["state_metrics"].items():
            rows.append({"window": window, "state": state, **values})
    return pd.DataFrame(rows)


def flatten_window_consistency_metrics(windows: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for window in WINDOW_ORDER:
        values = windows[window]["consistency"]
        row = {
            "window": window,
            "episodes_with_samples": windows[window]["episodes_with_samples"],
        }
        for key, value in values.items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    row[f"{key}__{subkey}"] = subvalue
            else:
                row[key] = value
        rows.append(row)
    return pd.DataFrame(rows)


def episode_state_metrics(eval_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for episode, group in eval_df.groupby("episode", sort=False):
        metrics = state_metrics(group)
        consistency = consistency_metrics(group)
        for state, values in metrics.items():
            rows.append(
                {
                    "episode": episode,
                    "state": state,
                    **values,
                    "nis_mean": consistency["nis_mean"],
                    "nees_mean": consistency["nees_mean"],
                    "innovation_joint_95_coverage": consistency[
                        "innovation_joint_95_coverage"
                    ],
                    "state_joint_95_coverage": consistency["state_joint_95_coverage"],
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the six-state affine KF on held-out test episodes only."
    )
    parser.add_argument("--identification-report", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument(
        "--csv",
        nargs="+",
        type=Path,
        default=None,
        help="Optional override for report['input_csv']; preserve the original file order.",
    )
    parser.add_argument("--out-dir", required=True, type=Path)

    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--q-scale", type=float, default=1.0)
    parser.add_argument("--control-column", default="actuator_torque_sum_nm")
    parser.add_argument(
        "--control-alignment",
        choices=["auto", "end-row", "start-row"],
        default="end-row",
    )
    parser.add_argument("--dt-tolerance", type=float, default=1.0e-9)

    parser.add_argument(
        "--command-columns",
        default="speed_setpoint_m_s",
        help="Comma-separated columns whose changes define command onset.",
    )
    parser.add_argument("--command-change-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--onset-end-ms", type=float, default=50.0)
    parser.add_argument("--recovery-end-ms", type=float, default=100.0)

    # Exact split reconstruction for reports that do not contain episode IDs.
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--allow-unverified-split", action="store_true")

    parser.add_argument("--init-pitch-source", choices=["truth", "zero"], default="truth")
    parser.add_argument("--init-position-std", type=float, default=0.010)
    parser.add_argument("--init-velocity-std", type=float, default=0.050)
    parser.add_argument("--init-pitch-std", type=float, default=0.030)
    parser.add_argument("--init-pitch-rate-std", type=float, default=0.300)
    parser.add_argument("--init-gyro-bias-std", type=float, default=0.050)
    parser.add_argument("--init-slip-std", type=float, default=0.050)

    parser.add_argument("--q-gyro-bias", type=float, default=None)
    parser.add_argument("--q-slip", type=float, default=None)
    parser.add_argument("--slip-phi", type=float, default=None)
    parser.add_argument("--slip-time-constant", type=float, default=None)
    parser.add_argument("--slip-phi-min", type=float, default=-0.999)
    parser.add_argument("--slip-phi-max", type=float, default=0.999999)
    parser.add_argument(
        "--process-fit-ratio",
        type=float,
        default=1.0,
        help="Fraction of TRAIN episodes used to estimate q_bg, q_slip, and slip phi.",
    )
    parser.add_argument("--process-fit-seed", type=int, default=0)

    parser.add_argument("--gyro-std", type=float, default=0.010)
    parser.add_argument("--encoder-velocity-std", type=float, default=0.000523259)
    parser.add_argument("--vision-position-std", type=float, default=0.005)
    parser.add_argument("--vision-velocity-std", type=float, default=0.030)
    parser.add_argument("--covariance-floor", type=float, default=1.0e-12)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0.")
    if not np.isfinite(args.q_scale) or args.q_scale <= 0.0:
        raise ValueError("--q-scale must be finite and positive.")
    if not 0.0 < args.process_fit_ratio <= 1.0:
        raise ValueError("--process-fit-ratio must be in (0,1].")
    if args.onset_end_ms <= 0.0 or args.recovery_end_ms <= args.onset_end_ms:
        raise ValueError("Require 0 < onset-end-ms < recovery-end-ms.")
    if args.command_change_tolerance < 0.0:
        raise ValueError("--command-change-tolerance must be non-negative.")
    if not np.isfinite(args.covariance_floor) or args.covariance_floor <= 0.0:
        raise ValueError("--covariance-floor must be finite and positive.")


def main() -> None:
    args = parse_args()
    validate_args(args)

    report_path = args.identification_report.resolve()
    report = load_report(report_path)

    if args.csv:
        csv_paths = [path.expanduser().resolve() for path in args.csv]
    else:
        raw_paths = report.get("input_csv")
        if not isinstance(raw_paths, list) or not raw_paths:
            raise ValueError(
                "The report does not contain a non-empty input_csv list. Pass --csv explicitly."
            )
        csv_paths = [resolve_input_path(raw, report_path) for raw in raw_paths]

    for path in csv_paths:
        if not path.exists():
            raise FileNotFoundError(f"Dataset CSV not found: {path}")

    model_path = (
        args.model.expanduser().resolve()
        if args.model is not None
        else (report_path.parent / "nominal_dynamics.npz").resolve()
    )
    identified = base.load_identified_model(model_path)

    all_df = load_identification_csvs(csv_paths)
    split, split_source = split_from_report_or_verified_reconstruction(
        report=report,
        report_path=report_path,
        all_df=all_df,
        n_files=len(csv_paths),
        split_seed=args.split_seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        allow_unverified=args.allow_unverified_split,
    )

    all_ids = set(all_df["episode"].astype(str).unique())
    unknown = sorted((set(split["train"]) | set(split["val"]) | set(split["test"])) - all_ids)
    if unknown:
        raise ValueError(f"Split manifest references episodes absent from the loaded CSVs: {unknown}")
    overlap = (
        set(split["train"]) & set(split["val"])
        | set(split["train"]) & set(split["test"])
        | set(split["val"]) & set(split["test"])
    )
    if overlap:
        raise ValueError(f"Split manifest contains overlapping episode IDs: {sorted(overlap)}")

    train_df = all_df[all_df["episode"].isin(split["train"])].copy()
    test_df = all_df[all_df["episode"].isin(split["test"])].copy()
    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Empty split after filtering: train rows={len(train_df)}, test rows={len(test_df)}"
        )

    required_columns = {
        "episode",
        "time_s",
        *base.TRUTH_COLUMNS,
        *base.MEASUREMENT_COLUMNS,
    }
    missing = sorted(required_columns.difference(all_df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    sort_columns = ["episode", "control_step"] if "control_step" in all_df.columns else ["episode", "time_s"]
    train_df = train_df.sort_values(sort_columns).reset_index(drop=True)
    test_df = test_df.sort_values(sort_columns).reset_index(drop=True)

    control_column = base.choose_control_column(
        all_df,
        model_control_name=identified.control_names[0],
        explicit=args.control_column,
    )
    alignment = base.resolve_control_alignment(args.control_alignment, control_column)

    command_columns = comma_list(args.command_columns)
    if not command_columns:
        raise ValueError("At least one --command-columns entry is required.")
    missing_commands = [name for name in command_columns if name not in test_df.columns]
    if missing_commands:
        raise ValueError(f"Command-onset columns are missing: {missing_commands}")

    numeric_columns = [
        "time_s",
        control_column,
        *command_columns,
        *base.TRUTH_COLUMNS,
        *base.MEASUREMENT_COLUMNS,
    ]
    numeric = all_df[numeric_columns].replace([np.inf, -np.inf], np.nan)
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError(f"Required numeric columns contain NaN/Inf: {bad}")

    dataset_dt = base.infer_dataset_dt(all_df)
    process_fit_df, process_fit_episodes = base.select_process_fit_episodes(
        train_df,
        ratio=args.process_fit_ratio,
        seed=args.process_fit_seed,
    )
    augmented = base.build_augmented_model(
        identified=identified,
        dataset_dt=dataset_dt,
        process_fit_df=process_fit_df,
        args=args,
    )
    observability = base.observability_diagnostics(augmented.A, augmented.H)
    initial_covariance = base.initial_covariance(args)

    onset_end_s = args.onset_end_ms / 1000.0
    recovery_end_s = args.recovery_end_ms / 1000.0
    output_rows: list[dict[str, Any]] = []
    onset_count = 0

    for episode, group in test_df.groupby("episode", sort=False):
        group = group.reset_index(drop=True)
        if group.empty:
            continue

        phases, elapsed, command_changed = command_phase_labels(
            group,
            command_columns=command_columns,
            command_tolerance=args.command_change_tolerance,
            onset_end_s=onset_end_s,
            recovery_end_s=recovery_end_s,
        )
        onset_count += int(np.sum(command_changed))

        first = group.iloc[0]
        estimator = base.AffineKalmanFilter(
            model=augmented,
            initial_mean=base.initial_state_from_row(first, args.init_pitch_source),
            initial_covariance=initial_covariance,
            covariance_floor=args.covariance_floor,
        )

        for local_index in range(len(group)):
            row = group.iloc[local_index]
            truth = base.truth_from_row(row)

            if local_index == 0:
                control = float("nan")
                predicted = estimator.mean.copy()
                predicted_covariance = estimator.covariance.copy()
                posterior = estimator.mean.copy()
                posterior_covariance = estimator.covariance.copy()
                innovation = np.full(4, np.nan)
                nis = float("nan")
                innovation_nll = float("nan")
            else:
                control = base.control_for_transition(
                    group,
                    target_row_index=local_index,
                    control_column=control_column,
                    alignment=alignment,
                )
                step = estimator.step(control, base.measurement_from_row(row))
                predicted = step.predicted_mean
                predicted_covariance = step.predicted_covariance
                posterior = step.posterior_mean
                posterior_covariance = step.posterior_covariance
                innovation = step.innovation
                nis = step.nis
                innovation_nll = step.innovation_nll

            prediction_error = base.state_error(predicted, truth)
            posterior_error = base.state_error(posterior, truth)
            nees = base.safe_nees(posterior_error, posterior_covariance)

            output: dict[str, Any] = {
                "episode": str(episode),
                "episode_original": json_scalar(row.get("_episode_original")),
                "source_file": str(row.get("_source_file", "")),
                "control_step": (
                    int(row["control_step"])
                    if "control_step" in row.index
                    else int(local_index)
                ),
                "time_s": float(row["time_s"]),
                "episode_row": int(local_index),
                "is_initial_row": int(local_index == 0),
                "command_phase": str(phases[local_index]),
                "time_since_command_onset_s": float(elapsed[local_index]),
                "command_changed": int(command_changed[local_index]),
                "control_input": control,
                "nis": nis,
                "nees": nees,
                "innovation_nll": innovation_nll,
                "innovation_gyro": float(innovation[0]),
                "innovation_encoder_velocity": float(innovation[1]),
                "innovation_vision_position": float(innovation[2]),
                "innovation_vision_velocity": float(innovation[3]),
            }
            for command_name in command_columns:
                output[f"command__{command_name}"] = float(row[command_name])
            base.append_state_columns(output, "pred", predicted)
            base.append_state_columns(output, "kf", posterior)
            base.append_state_columns(output, "true", truth)
            base.append_state_columns(output, "pred_error", prediction_error)
            base.append_state_columns(output, "error", posterior_error)
            output.update(base.covariance_row("pred", predicted_covariance))
            output.update(base.covariance_row("kf", posterior_covariance))
            output_rows.append(output)

    replay_df = pd.DataFrame(output_rows)
    if replay_df.empty:
        raise ValueError("No held-out test rows were replayed.")

    eval_df = replay_df[
        (replay_df["episode_row"] >= args.warmup_steps)
        & (replay_df["is_initial_row"] == 0)
    ].copy()
    if eval_df.empty:
        raise ValueError("No evaluation rows remain after the requested warmup.")

    windows = summarize_windows(eval_df)
    split_manifest = {
        "source": split_source,
        "train": split["train"],
        "val": split["val"],
        "test": split["test"],
        "counts": {
            "train_episodes": len(split["train"]),
            "val_episodes": len(split["val"]),
            "test_episodes": len(split["test"]),
            "train_rows_loaded": int(len(train_df)),
            "test_rows_loaded": int(len(test_df)),
        },
    }

    metrics: dict[str, Any] = {
        "baseline": {
            "filter": "six-state affine Kalman filter",
            "identified_model": str(model_path),
            "identification_report": str(report_path),
            "input_csv": [str(path) for path in csv_paths],
            "warmup_steps": int(args.warmup_steps),
            "warmup_s": float(args.warmup_steps * augmented.dt),
            "q_scale": float(args.q_scale),
            "control_column": control_column,
            "control_alignment": alignment,
            "command_columns": command_columns,
            "onset_window_s": [0.0, onset_end_s],
            "recovery_window_s": [onset_end_s, recovery_end_s],
            "steady_window": f"> {recovery_end_s:g} s after latest command onset",
        },
        "split": split_manifest,
        "data_leakage_guard": {
            "process_statistics_fit_split": "train only",
            "process_fit_ratio_within_train": float(args.process_fit_ratio),
            "process_fit_episodes": [str(value) for value in process_fit_episodes],
            "test_episode_count": int(test_df["episode"].nunique()),
        },
        "model": {
            "saved_state_order": list(identified.state_names),
            "canonical_state_order": list(base.STATE_NAMES),
            "saved_control_names": list(identified.control_names),
            "dt_s": float(augmented.dt),
            "process_parameters": {
                "q_scale": float(args.q_scale),
                "slip_phi": float(augmented.slip_phi),
                "slip_time_constant_s": (
                    None
                    if augmented.slip_phi <= 0.0
                    or abs(augmented.slip_phi - 1.0) < 1.0e-15
                    else float(-augmented.dt / math.log(augmented.slip_phi))
                ),
                "q_gyro_bias_discrete": float(augmented.q_gyro_bias),
                "q_slip_discrete": float(augmented.q_slip),
                "Q6_diagonal": np.diag(augmented.Q).tolist(),
            },
            "measurement_noise_R_diagonal": np.diag(augmented.R).tolist(),
            "observability": observability,
        },
        "evaluation": {
            "rows_replayed": int(len(replay_df)),
            "rows_after_warmup": int(len(eval_df)),
            "detected_command_changes_after_episode_start": int(onset_count),
            "windows": windows,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    replay_path = args.out_dir / "heldout_test_replay.csv"
    metrics_path = args.out_dir / "heldout_test_metrics.json"
    state_csv_path = args.out_dir / "window_state_metrics.csv"
    consistency_csv_path = args.out_dir / "window_consistency_metrics.csv"
    episode_csv_path = args.out_dir / "episode_state_metrics.csv"
    split_path = args.out_dir / "split_manifest_used.json"

    replay_df.to_csv(replay_path, index=False)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    flatten_window_state_metrics(windows).to_csv(state_csv_path, index=False)
    flatten_window_consistency_metrics(windows).to_csv(consistency_csv_path, index=False)
    episode_state_metrics(eval_df).to_csv(episode_csv_path, index=False)
    split_path.write_text(json.dumps(split_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Held-out affine KF test baseline ===")
    print(f"split source               : {split_source}")
    print(f"train/val/test episodes    : {len(split['train'])}/{len(split['val'])}/{len(split['test'])}")
    print(f"test episode IDs           : {split['test']}")
    print(f"dt                         : {augmented.dt:.9g} s")
    print(f"warmup                     : {args.warmup_steps} steps = {args.warmup_steps * augmented.dt:.6g} s")
    print(f"control                    : {control_column} ({alignment})")
    print(f"Q4 scale                   : {args.q_scale:.6g}")
    print(
        "observability              : "
        f"rank {observability['rank']}/{observability['state_dimension']}, "
        f"condition={observability['condition_number']:.6g}"
    )

    for window in WINDOW_ORDER:
        consistency = windows[window]["consistency"]
        print(f"\n[{window}] rows={consistency['n_rows']:,}")
        for state, values in windows[window]["state_metrics"].items():
            rmse = values["rmse"]
            coverage = values["marginal_95_coverage"]
            if rmse is None:
                print(f"  {state:22s} no samples")
            else:
                print(
                    f"  {state:22s} RMSE={rmse:.6g} | "
                    f"coverage95={coverage:.4f}"
                )
        print(
            f"  NIS mean={consistency['nis_mean']} (expected 4), "
            f"NEES mean={consistency['nees_mean']} (expected 6)"
        )
        print(
            "  joint coverage95: "
            f"innovation={consistency['innovation_joint_95_coverage']}, "
            f"state={consistency['state_joint_95_coverage']}"
        )

    print("\nSaved:")
    for path in (
        replay_path,
        metrics_path,
        state_csv_path,
        consistency_csv_path,
        episode_csv_path,
        split_path,
    ):
        print(f"  - {path}")


if __name__ == "__main__":
    main()
