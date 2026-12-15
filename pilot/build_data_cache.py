"""Build the hourly PhysioNet 2019 cache (cleaned and log transformed, not standardised)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent  # repository root: data/
RAW_ROOT = ROOT / "data" / "raw_physionet2019"
CACHE_PATH = ROOT / "data" / "e16_cache.npz"
SPLIT_SEED = 16016
N_HOURS = 72

VARIABLES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
STATIC_VARIABLES = ["Age", "Gender", "HospAdmTime"]
LABEL_COLUMN = "SepsisLabel"

# variables that get a log transform (fixed list)
E15_LOG_VARIABLES = [
    "AST", "BUN", "Alkalinephos", "Creatinine", "Bilirubin_direct", "Glucose",
    "Lactate", "Magnesium", "Potassium", "Bilirubin_total", "TroponinI", "PTT",
    "WBC",
]


def _invalid_values(values: np.ndarray, variables: list[str]) -> np.ndarray:
    """Copy E15's P19 impossible-value rule: negative values except BaseExcess,
    and pH outside [6.5, 8.0], are missing.
    """
    invalid = np.zeros(values.shape, dtype=bool)
    finite = np.isfinite(values)
    for j, name in enumerate(variables):
        if name.casefold() != "baseexcess":
            invalid[:, j] |= finite[:, j] & (values[:, j] < 0)
        if name.casefold() == "ph":
            invalid[:, j] |= finite[:, j] & ((values[:, j] < 6.5) | (values[:, j] > 8.0))
    return invalid


def _apply_log_list(x: np.ndarray, m: np.ndarray) -> None:
    for name in E15_LOG_VARIABLES:
        j = VARIABLES.index(name)
        observed = m[:, :, j] == 1
        x[:, :, j][observed] = np.log1p(x[:, :, j][observed])


def _first_finite(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite[0]) if finite.size else float("nan")


def _read_hospital(hospital: str) -> dict[str, np.ndarray]:
    paths = sorted((RAW_ROOT / f"training_set{hospital}").glob("*.psv"), key=lambda p: p.name)
    if not paths:
        raise FileNotFoundError(f"No .psv files found under training_set{hospital}")

    n, d = len(paths), len(VARIABLES)
    x = np.full((n, N_HOURS, d), np.nan, dtype=np.float32)
    m = np.zeros((n, N_HOURS, d), dtype=np.int8)
    label = np.zeros((n, N_HOURS), dtype=np.int8)
    length = np.zeros(n, dtype=np.int16)
    static = np.full((n, len(STATIC_VARIABLES)), np.nan, dtype=np.float32)
    patient_ids = np.empty(n, dtype="U64")

    usecols = VARIABLES + STATIC_VARIABLES + [LABEL_COLUMN]
    for i, path in enumerate(paths):
        frame = pd.read_csv(
            path, sep="|", usecols=usecols, dtype=np.float32, na_values=["NaN"]
        ).iloc[:N_HOURS]
        rows = len(frame)
        length[i] = rows
        patient_ids[i] = f"{hospital}:{path.stem}"
        if rows:
            values = frame[VARIABLES].to_numpy(dtype=np.float64, copy=True)
            invalid = _invalid_values(values, VARIABLES)
            values[invalid] = np.nan
            for name in E15_LOG_VARIABLES:
                j = VARIABLES.index(name)
                finite = np.isfinite(values[:, j])
                values[finite, j] = np.log1p(values[finite, j])
            x[i, :rows] = values.astype(np.float32)
            m[i, :rows] = np.isfinite(values).astype(np.int8)
            labels = frame[LABEL_COLUMN].to_numpy(dtype=np.float32, copy=False)
            label[i, :rows] = np.where(np.isfinite(labels), labels, 0).astype(np.int8)
            for j, name in enumerate(STATIC_VARIABLES):
                static[i, j] = _first_finite(
                    frame[name].to_numpy(dtype=np.float64, copy=False)
                )
        if (i + 1) % 5000 == 0:
            print(f"Hospital {hospital}: read {i + 1:,}/{n:,} patients", flush=True)

    # fixed patient-level split per hospital
    rng = np.random.default_rng(SPLIT_SEED + (0 if hospital == "A" else 1))
    order = rng.permutation(n)
    n_train = int(np.floor(0.70 * n))
    n_val = int(np.floor(0.15 * n))
    split = np.full(n, 2, dtype=np.int8)
    split[order[:n_train]] = 0
    split[order[n_train:n_train + n_val]] = 1

    return {
        "x": x,
        "m": m,
        "label": label,
        "length": length,
        "static": static,
        "patient_ids": patient_ids,
        "split": split,
    }


def main() -> None:
    payload: dict[str, np.ndarray] = {
        "variables": np.asarray(VARIABLES, dtype="U32"),
        "static_variables": np.asarray(STATIC_VARIABLES, dtype="U32"),
        "log_variables": np.asarray(E15_LOG_VARIABLES, dtype="U32"),
        "split_seed": np.asarray(SPLIT_SEED, dtype=np.int32),
    }
    for hospital in ("A", "B"):
        arrays = _read_hospital(hospital)
        for name, values in arrays.items():
            payload[f"{hospital}_{name}"] = values
        septic_patients = int(np.any(arrays["label"] == 1, axis=1).sum())
        positive_hours = int(arrays["label"].sum())
        mean_length = float(arrays["length"].mean())
        print(
            f"Hospital {hospital}: patients={len(arrays['length']):,}, "
            f"septic patients={septic_patients:,}, positive hours={positive_hours:,}, "
            f"mean length={mean_length:.2f}, "
            f"split seed={SPLIT_SEED + (0 if hospital == 'A' else 1)}",
            flush=True,
        )

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_PATH, **payload)
    print(f"Wrote {CACHE_PATH} ({CACHE_PATH.stat().st_size / 1024**2:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
