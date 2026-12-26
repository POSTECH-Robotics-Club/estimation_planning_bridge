#!/usr/bin/env python3
"""Print validation_model_comparison.csv in a narrow terminal-friendly format."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def value(row: pd.Series, key: str) -> str:
    raw = row.get(key, np.nan)
    if isinstance(raw, (bool, np.bool_)):
        return str(bool(raw))
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return str(raw)
    return "nan" if not np.isfinite(number) else f"{number:.6g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="?",
        type=Path,
        default=Path("models/onset_correction_v002/validation_model_comparison.csv"),
    )
    args = parser.parse_args()
    df = pd.read_csv(args.csv)

    required = {
        "candidate",
        "q_mode",
        "first5_augmented_md2_mean",
        "first5_nis_mean",
        "first5_nees_mean",
        "steady_nis_mean",
        "steady_nees_mean",
        "steady_max_rmse_ratio_vs_M0",
        "steady_rmse_feasible",
        "validation_objective",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing columns in {args.csv}: {missing}")

    for _, row in df.iterrows():
        print(f"[{row['candidate']}]  Q={row['q_mode']}")
        print(
            "  first 5 ms : "
            f"MD2={value(row, 'first5_augmented_md2_mean')}, "
            f"NIS={value(row, 'first5_nis_mean')}, "
            f"NEES={value(row, 'first5_nees_mean')}"
        )
        print(
            "  steady     : "
            f"NIS={value(row, 'steady_nis_mean')}, "
            f"NEES={value(row, 'steady_nees_mean')}, "
            f"max RMSE ratio={value(row, 'steady_max_rmse_ratio_vs_M0')}"
        )
        print(
            "  selection  : "
            f"feasible={value(row, 'steady_rmse_feasible')}, "
            f"objective={value(row, 'validation_objective')}"
        )
        print()


if __name__ == "__main__":
    main()
