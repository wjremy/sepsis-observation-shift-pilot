"""E26s: imposed testing policies on pooled PhysioNet 2019 data, and the fixes.

A SIRS-driven policy removes lab measurements; the SIRS variables themselves are
hidden from the model. Part 1 trains gru_A on policy A and gru_B on each B policy.
Part 2 fine-tunes gru_A on k labelled B patients for each arm in PART2_ARMS.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np


PILOT = Path(__file__).resolve().parent  # pilot/: analysis outputs
ROOT = PILOT.parent  # repo root: data/ and results/ (model checkpoints)
CACHE_PATH = ROOT / "data" / "e16_cache.npz"
SITES = ("A", "B")
SPLIT_NAMES = {0: "train", 1: "validation", 2: "test"}
SPLIT_SEED = 16016
POLICY_SEED = 26027
SAMPLE_SEED = 260260
MODEL_SEEDS = (26101, 26102)
STRENGTHS = ("none", "moderate", "strong")
B_POLICIES = ("same", "rate", "uninformative", "flipped")
LO_PROBABILITY = {"none": 1.0, "moderate": 0.3, "strong": 0.05}
VITAL_VARIABLES = ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2")
# SIRS driver: the policy depends on these variables, which the model never sees.
DRIVER_VARIABLES = ("Temp", "HR", "Resp", "WBC")
EXPERIMENT_NAME = "E26s"
MODEL_VARIABLE_COUNT = 34 - len(DRIVER_VARIABLES)
POLICY_LAB_EXCLUSIONS: tuple[str, ...] = ("WBC",)
POLICY_LAB_COUNT = 25
CACHE_LOG_VARIABLES: frozenset[str] = frozenset()
PART2_CONDITIONS = (("strong", "flipped"), ("moderate", "flipped"))
K_VALUES = (25, 50, 100, 200)
DRAWS = (1, 2, 3)
PART2_ARMS = (
    "ft_full_k", "ft_full_lr1_k", "ft_testing_k", "ft_values_k", "ft_out_k",
)
RUN_COLUMNS = (
    "condition", "part", "arm", "k", "draw", "seed", "eval", "w",
    "AUROC", "AUPRC", "log loss", "n fit patients", "n septic patients",
    "epochs", "seconds", "kept share train", "kept share test",
)
KEY_COLUMNS = ("condition", "part", "arm", "k", "draw", "seed", "eval")


def _variable_indices(variable_names: list[str] | tuple[str, ...]) -> dict[str, int]:
    names = [str(name) for name in variable_names]
    if len(set(names)) != len(names):
        raise ValueError("variable_names must not contain duplicates")
    return {name: index for index, name in enumerate(names)}


def _lab_variables(variable_names: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    names = tuple(str(name) for name in variable_names)
    if len(names) != 34:
        raise ValueError(f"E26 expects the 34 E16 variables, found {len(names)}")
    missing = [name for name in VITAL_VARIABLES if name not in names]
    if missing:
        raise ValueError(f"E16 cache is missing expected vitals: {missing}")
    labs = tuple(
        name for name in names
        if name not in VITAL_VARIABLES and name not in POLICY_LAB_EXCLUSIONS
    )
    if len(labs) != POLICY_LAB_COUNT:
        raise AssertionError(
            f"{EXPERIMENT_NAME} policy must act on {POLICY_LAB_COUNT} labs, found {len(labs)}"
        )
    return labs


def _load_pooled_data(smoke: bool = False) -> tuple[dict[str, np.ndarray], list[str], dict[str, Any]]:
    """Pool A and B while preserving each E16 patient split."""
    global CACHE_LOG_VARIABLES
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(f"Missing {CACHE_PATH}; run build_data_cache.py first")
    keys = ("x", "m", "label", "length", "static", "patient_ids", "split")
    with np.load(CACHE_PATH, allow_pickle=False) as cache:
        names = cache["variables"].astype(str).tolist()
        CACHE_LOG_VARIABLES = frozenset(cache["log_variables"].astype(str).tolist())
        if "WBC" not in CACHE_LOG_VARIABLES:
            raise ValueError("E26s expects WBC in the cache's log_variables list")
        static_names = cache["static_variables"].astype(str).tolist()
        pooled: dict[str, np.ndarray] = {}
        site_counts = {}
        for site in SITES:
            site_counts[site] = int(len(cache[f"{site}_label"]))
        for key in keys:
            site_arrays = [cache[f"{site}_{key}"] for site in SITES]
            pooled[key] = np.concatenate(site_arrays, axis=0)
        pooled["source_site"] = np.concatenate(
            [np.full(site_counts[site], site, dtype="U1") for site in SITES]
        )
        split_seed = int(cache["split_seed"])
    if len(pooled["label"]) != 40336:
        raise ValueError(f"E26 expects 40,336 pooled patients, found {len(pooled['label'])}")
    if split_seed != SPLIT_SEED:
        raise ValueError(f"Expected E16 split seed {SPLIT_SEED}, found {split_seed}")
    metadata: dict[str, Any] = {
        "split_seed": split_seed,
        "site_counts": site_counts,
        "split_counts": {
            SPLIT_NAMES[split]: int(np.sum(pooled["split"] == split))
            for split in SPLIT_NAMES
        },
        "variables": names,
        "static_variables": static_names,
    }
    if smoke:
        pooled = _smoke_subset(pooled)
        metadata["full_patient_count"] = 40336
        metadata["split_counts"] = {
            SPLIT_NAMES[split]: int(np.sum(pooled["split"] == split))
            for split in SPLIT_NAMES
        }
    return pooled, names, metadata


def _patient_septic(labels: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    lengths = np.asarray(lengths, dtype=np.int64)
    return np.asarray(
        [bool(np.any(labels[i, : int(lengths[i])] > 0)) for i in range(len(lengths))],
        dtype=np.int8,
    )


def _smoke_subset(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Select 600 pooled patients with the E16 70/15/15 split and k=25 support."""
    wanted = {0: 420, 1: 90, 2: 90}
    septic = _patient_septic(data["label"], data["length"]).astype(bool)
    rng = np.random.default_rng(SAMPLE_SEED)
    selected_parts: list[np.ndarray] = []
    for split, size in wanted.items():
        candidates = np.flatnonzero(data["split"] == split)
        positive = candidates[septic[candidates]]
        negative = candidates[~septic[candidates]]
        if len(candidates) < size or not len(positive) or not len(negative):
            raise ValueError(f"Pooled split {split} cannot support the E26 smoke subset")
        n_positive = int(round(size * len(positive) / len(candidates)))
        if split == 0:
            n_positive = max(30, n_positive)
        else:
            n_positive = max(1, n_positive)
        n_positive = min(n_positive, size - 1, len(positive))
        n_negative = size - n_positive
        if n_negative > len(negative):
            n_negative = len(negative)
            n_positive = size - n_negative
        picked_positive = rng.choice(positive, size=n_positive, replace=False)
        picked_negative = rng.choice(negative, size=n_negative, replace=False)
        selected_parts.append(rng.permutation(np.concatenate((picked_positive, picked_negative))))
    indices = np.concatenate(selected_parts)
    result = {key: value[indices] for key, value in data.items()}
    if len(result["split"]) != 600 or any(
        int(np.sum(result["split"] == split)) != wanted[split] for split in wanted
    ):
        raise AssertionError("E26 smoke subset does not contain 600 patients in a 70/15/15 split")
    if int(_patient_septic(result["label"][result["split"] == 0],
                           result["length"][result["split"] == 0]).sum()) < 25:
        raise AssertionError("E26 smoke training split has too few septic patients for k=25")
    return result


def _last_recorded(
    x_raw: np.ndarray, m: np.ndarray, index: int
) -> tuple[np.ndarray, np.ndarray]:
    n, n_hours, _ = x_raw.shape
    last_values = np.full((n, n_hours), np.nan, dtype=np.float64)
    has_value = np.zeros((n, n_hours), dtype=bool)
    last = np.full(n, np.nan, dtype=np.float64)
    seen = np.zeros(n, dtype=bool)
    for hour in range(n_hours):
        observed = np.asarray(m[:, hour, index], dtype=bool) & np.isfinite(x_raw[:, hour, index])
        last = np.where(observed, x_raw[:, hour, index], last)
        seen |= observed
        last_values[:, hour] = last
        has_value[:, hour] = seen
    return last_values, has_value


def _worrying_hours(
    x_raw: np.ndarray, m: np.ndarray, variable_names: list[str] | tuple[str, ...]
) -> np.ndarray:
    """Causal SIRS driver (two or more criteria) from carried-forward values;
    unseen criteria are not met."""
    index = _variable_indices(variable_names)
    temp, temp_seen = _last_recorded(x_raw, m, index["Temp"])
    if "WBC" not in CACHE_LOG_VARIABLES:
        raise ValueError("E26s requires WBC to be listed in the cache's log_variables")
    hr, hr_seen = _last_recorded(x_raw, m, index["HR"])
    resp, resp_seen = _last_recorded(x_raw, m, index["Resp"])
    wbc_log1p, wbc_seen = _last_recorded(x_raw, m, index["WBC"])
    wbc = np.expm1(wbc_log1p)
    sirs_count = (
        (temp_seen & ((temp > 38.0) | (temp < 36.0))).astype(np.int8)
        + (hr_seen & (hr > 90.0)).astype(np.int8)
        + (resp_seen & (resp > 20.0)).astype(np.int8)
        + (wbc_seen & ((wbc > 12.0) | (wbc < 4.0))).astype(np.int8)
    )
    return sirs_count >= 2


def _apply_policy(
    x_raw: np.ndarray,
    m: np.ndarray,
    variable_names: list[str] | tuple[str, ...],
    strength: str,
    policy: str,
    a_share: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """P19 E22 policy: remove lab tests conditional on the selected driver."""
    if x_raw.ndim != 3 or m.shape != x_raw.shape:
        raise ValueError("x_raw and m must have matching shape [patients, hours, variables]")
    if strength not in LO_PROBABILITY:
        raise ValueError(f"Unknown strength {strength!r}")
    if policy not in ("A", *B_POLICIES):
        raise ValueError(f"Unknown B policy {policy!r}")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    labs = _lab_variables(variable_names)
    index = _variable_indices(variable_names)
    worrying = _worrying_hours(x_raw, m, variable_names)
    p_lo = LO_PROBABILITY[strength]
    if policy in ("A", "same"):
        probability = np.where(worrying, 1.0, p_lo)
    elif policy == "rate":
        probability = np.where(worrying, 1.0, p_lo) * 0.5
    elif policy == "flipped":
        probability = np.where(worrying, p_lo, 1.0)
    else:
        if not np.isfinite(a_share) or not 0.0 <= a_share <= 1.0:
            raise ValueError("uninformative policy requires A train share in [0, 1]")
        probability = np.full(worrying.shape, float(a_share), dtype=np.float64)

    output_x = np.array(x_raw, dtype=np.result_type(x_raw.dtype, np.float32), copy=True)
    output_m = np.array(m, copy=True)
    columns = [index[name] for name in labs]
    lab_measured = np.asarray(m[:, :, columns], dtype=bool)
    draws = rng.random(lab_measured.shape)
    keep = draws < probability[:, :, None]
    delete = lab_measured & ~keep
    lab_x = output_x[:, :, columns]
    lab_m = output_m[:, :, columns]
    lab_x[delete] = np.nan
    lab_m[delete] = 0
    output_x[:, :, columns] = lab_x
    output_m[:, :, columns] = lab_m
    return output_x, output_m


def _policy_rng_seed(strength: str, policy: str, split_id: int) -> int:
    """Match E22's split-specific seed offsets with a new E26 base seed."""
    policy_index = 0 if policy in ("A", "same") else B_POLICIES.index(policy) + 1
    return POLICY_SEED + STRENGTHS.index(strength) * 10000 + policy_index * 100 + split_id


def _a_train_share(
    source: dict[str, np.ndarray], variable_names: list[str] | tuple[str, ...], strength: str
) -> float:
    labs = _lab_variables(variable_names)
    columns = [ _variable_indices(variable_names)[name] for name in labs ]
    indices = np.flatnonzero(source["split"] == 0)
    rng = np.random.default_rng(_policy_rng_seed(strength, "A", 0))
    _x_a, m_a = _apply_policy(
        source["x"][indices], source["m"][indices], variable_names,
        strength, "A", 0.0, rng,
    )
    denominator = int(np.asarray(source["m"][indices][:, :, columns], dtype=bool).sum())
    numerator = int(np.asarray(m_a[:, :, columns], dtype=bool).sum())
    return numerator / denominator if denominator else float("nan")


def _policy_data(
    source: dict[str, np.ndarray],
    variable_names: list[str] | tuple[str, ...],
    strength: str,
    policy: str,
    a_share: float,
) -> dict[str, np.ndarray]:
    output = dict(source)
    output["x"] = source["x"].copy()
    output["m"] = source["m"].copy()
    for split_id in (0, 1, 2):
        selected = np.flatnonzero(source["split"] == split_id)
        rng = np.random.default_rng(_policy_rng_seed(strength, policy, split_id))
        transformed_x, transformed_m = _apply_policy(
            source["x"][selected], source["m"][selected], variable_names,
            strength, policy, a_share, rng,
        )
        output["x"][selected] = transformed_x
        output["m"][selected] = transformed_m
    return output


def _lab_share(
    before_m: np.ndarray,
    after_m: np.ndarray,
    variable_names: list[str] | tuple[str, ...],
    indices: np.ndarray,
) -> float:
    columns = [_variable_indices(variable_names)[name] for name in _lab_variables(variable_names)]
    denominator = int(np.asarray(before_m[indices][:, :, columns], dtype=bool).sum())
    if denominator == 0:
        return float("nan")
    return int(np.asarray(after_m[indices][:, :, columns], dtype=bool).sum()) / denominator


def _remove_driver_inputs(
    data: dict[str, np.ndarray], variable_names: list[str] | tuple[str, ...]
) -> tuple[dict[str, np.ndarray], list[str]]:
    index = _variable_indices(variable_names)
    missing = [name for name in DRIVER_VARIABLES if name not in index]
    if missing:
        raise ValueError(f"{EXPERIMENT_NAME} driver variables are absent: {missing}")
    columns = sorted(index[name] for name in DRIVER_VARIABLES)
    reduced = dict(data)
    reduced["x"] = np.delete(data["x"], columns, axis=2)
    reduced["m"] = np.delete(data["m"], columns, axis=2)
    reduced_names = [str(name) for name in variable_names if name not in DRIVER_VARIABLES]
    if any(name in reduced_names for name in DRIVER_VARIABLES):
        raise AssertionError("A SIRS driver variable remains in model input names")
    if (reduced["x"].shape[2] != MODEL_VARIABLE_COUNT
            or reduced["m"].shape != reduced["x"].shape):
        raise AssertionError(
            f"{EXPERIMENT_NAME} model inputs must contain {MODEL_VARIABLE_COUNT} variables"
        )
    return reduced, reduced_names


def _assert_policy_invariants(
    source: dict[str, np.ndarray],
    transformed: dict[str, np.ndarray],
    variable_names: list[str] | tuple[str, ...],
) -> None:
    before_m = np.asarray(source["m"], dtype=bool)
    after_m = np.asarray(transformed["m"], dtype=bool)
    if np.any(after_m & ~before_m):
        raise AssertionError("policy added a measurement")
    index = _variable_indices(variable_names)
    lab_columns = [index[name] for name in _lab_variables(variable_names)]
    lab_set = set(lab_columns)
    non_lab_columns = [j for j in range(len(index)) if j not in lab_set]
    deleted = before_m[:, :, lab_columns] & ~after_m[:, :, lab_columns]
    before_x = np.asarray(source["x"])
    after_x = np.asarray(transformed["x"])
    before_lab_x = before_x[:, :, lab_columns]
    after_lab_x = after_x[:, :, lab_columns]
    if np.any(np.isfinite(after_lab_x[deleted])):
        raise AssertionError("deleted lab values were not set to NaN")
    unchanged_lab_cells = ~deleted
    if not np.array_equal(
        before_lab_x[unchanged_lab_cells], after_lab_x[unchanged_lab_cells], equal_nan=True
    ):
        raise AssertionError("policy changed a lab cell that was not deleted")
    if not np.array_equal(
        source["m"][:, :, non_lab_columns], transformed["m"][:, :, non_lab_columns]
    ):
        raise AssertionError("policy changed a non-lab mask, including vitals")
    if not np.array_equal(
        before_x[:, :, non_lab_columns], after_x[:, :, non_lab_columns], equal_nan=True
    ):
        raise AssertionError("policy changed a non-lab value, including Temp/Resp")
    for key in ("label", "length", "static", "split", "patient_ids"):
        if key in source:
            left, right = np.asarray(source[key]), np.asarray(transformed[key])
            use_nan = left.dtype.kind in "fc" and right.dtype.kind in "fc"
            if not np.array_equal(left, right, equal_nan=use_nan):
                raise AssertionError(f"policy changed {key}")


def _valid_hour_mask(lengths: np.ndarray, n_hours: int) -> np.ndarray:
    return np.arange(n_hours, dtype=np.int64)[None, :] < np.asarray(lengths, dtype=np.int64)[:, None]


def _worry_share(
    raw: dict[str, np.ndarray], variable_names: list[str] | tuple[str, ...], indices: np.ndarray
) -> float:
    worrying = _worrying_hours(raw["x"][indices], raw["m"][indices], variable_names)
    valid = _valid_hour_mask(raw["length"][indices], raw["x"].shape[1])
    return float(worrying[valid].mean()) if np.any(valid) else float("nan")


def _policy_check(smoke: bool = False) -> None:
    """Validate P19 policy draws and invariants using NumPy only."""
    data, names, metadata = _load_pooled_data(smoke=smoke)
    labs = _lab_variables(names)
    input_probe = dict(data)
    input_probe["x"] = data["x"][:1]
    input_probe["m"] = data["m"][:1]
    reduced, reduced_names = _remove_driver_inputs(input_probe, names)
    if (any(name in reduced_names for name in DRIVER_VARIABLES)
            or reduced["x"].shape[2] != MODEL_VARIABLE_COUNT):
        raise AssertionError(f"{EXPERIMENT_NAME} model-input removal check failed")
    removed_label = "Temp/HR/Resp/WBC"
    print(
        f"{EXPERIMENT_NAME} policy-check: patients={len(data['label'])} split_seed={metadata['split_seed']} "
        f"splits={metadata['split_counts']} labs={len(labs)} "
        f"model_variables={MODEL_VARIABLE_COUNT} "
        f"{removed_label}_model_input=absent policy_seed={POLICY_SEED}"
    )
    print("worrying_hours split share: " + " ".join(
        f"{name}={_worry_share(data, names, np.flatnonzero(data['split'] == split)):.6f}"
        for split, name in ((0, "train"), (2, "test"))
    ))
    for site in SITES:
        selected = np.flatnonzero(data["source_site"] == site)
        print(f"worrying_hours hospital_{site}={_worry_share(data, names, selected):.6f}")

    train = np.flatnonzero(data["split"] == 0)
    test = np.flatnonzero(data["split"] == 2)
    for strength in STRENGTHS:
        a_share = _a_train_share(data, names, strength)
        for policy in B_POLICIES:
            shifted = _policy_data(data, names, strength, policy, a_share)
            _assert_policy_invariants(data, shifted, names)
            train_share = _lab_share(data["m"], shifted["m"], names, train)
            test_share = _lab_share(data["m"], shifted["m"], names, test)
            print(
                f"{strength} {policy} kept_lab_train={train_share:.6f} "
                f"kept_lab_test={test_share:.6f} A_train_share={a_share:.6f}"
            )
            if policy == "same":
                for split_id in (0, 1, 2):
                    selected = np.flatnonzero(data["split"] == split_id)
                    a_x, a_m = _apply_policy(
                        data["x"][selected], data["m"][selected], names,
                        strength, "A", a_share,
                        np.random.default_rng(_policy_rng_seed(strength, "A", split_id)),
                    )
                    if not np.array_equal(a_m, shifted["m"][selected]) or not np.array_equal(
                        a_x, shifted["x"][selected], equal_nan=True
                    ):
                        raise AssertionError("B=same does not reproduce A exactly")
            if policy == "uninformative":
                if abs(train_share - a_share) > 0.01 or abs(test_share - a_share) > 0.01:
                    raise AssertionError("uninformative share does not match the A train rate")
            if policy == "rate":
                if (abs(train_share - 0.5 * a_share) > 0.01
                        or abs(test_share - 0.5 * a_share) > 0.01):
                    raise AssertionError("rate policy does not halve the A measurement rate")
            if strength == "none":
                if policy in ("same", "flipped", "uninformative"):
                    if not np.array_equal(shifted["m"], data["m"]):
                        raise AssertionError(f"none/{policy} should keep all lab measurements")
                elif policy == "rate":
                    if not 0.48 <= train_share <= 0.52 or not 0.48 <= test_share <= 0.52:
                        raise AssertionError("none/rate kept share is not close to one half")
    print(
        "Checks: none keeps all under same/flipped; rate halves the A rate; "
        "uninformative matches the A train share (1 under none); "
        "vitals and labels/lengths are unchanged; only measured labs "
        f"are removed; same=A exactly; {removed_label} are removed from "
        f"{MODEL_VARIABLE_COUNT} model variables."
    )


def _canonical(value: Any) -> str:
    text = str(value if value is not None else "").strip()
    if text in ("", "None"):
        return ""
    try:
        numeric = float(text)
        if numeric.is_integer():
            return str(int(numeric))
    except ValueError:
        pass
    return text


def _row_key(row: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(_canonical(row.get(name, "")) for name in KEY_COLUMNS)


def _write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _load_rows(path: Path) -> tuple[list[dict[str, str]], set[tuple[str, ...]]]:
    if not path.exists() or path.stat().st_size == 0:
        return [], set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != RUN_COLUMNS:
            raise ValueError(f"Unexpected E26 CSV columns in {path}")
        by_key: dict[tuple[str, ...], dict[str, str]] = {}
        for row in reader:
            by_key[_row_key(row)] = {
                name: str(row.get(name, "") or "") for name in RUN_COLUMNS
            }
    rows = list(by_key.values())
    with path.open("r", encoding="utf-8") as handle:
        original_count = max(0, sum(1 for _ in handle) - 1)
    if original_count != len(rows):
        _write_csv_rows(path, rows)
    return rows, set(by_key)


def _append_row(
    path: Path,
    rows: list[dict[str, Any]],
    done: set[tuple[str, ...]],
    row: dict[str, Any],
) -> None:
    key = _row_key(row)
    if key in done:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_COLUMNS, extrasaction="ignore")
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
    rows.append({name: str(row.get(name, "") or "") for name in RUN_COLUMNS})
    done.add(key)


def _has_row(
    done: set[tuple[str, ...]], condition: str, part: int, arm: str, k: int | str,
    draw: int, seed: int, evaluation: str,
) -> bool:
    stub = {
        "condition": condition, "part": part, "arm": arm, "k": k,
        "draw": draw, "seed": seed, "eval": evaluation,
    }
    return _row_key(stub) in done


def _condition_name(strength: str, policy: str) -> str:
    return f"{strength}_{policy}"


def _share_fields(
    raw: dict[str, np.ndarray], transformed: dict[str, np.ndarray],
    variable_names: list[str],
) -> tuple[float, float]:
    return (
        _lab_share(raw["m"], transformed["m"], variable_names,
                   np.flatnonzero(raw["split"] == 0)),
        _lab_share(raw["m"], transformed["m"], variable_names,
                   np.flatnonzero(raw["split"] == 2)),
    )


def _prepare_policy(
    raw: dict[str, np.ndarray],
    names: list[str],
    strength: str,
    policy: str,
    a_share: float,
    e16: Any,
    scaler: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    policy_data = _policy_data(raw, names, strength, policy, a_share)
    reduced, model_names = _remove_driver_inputs(policy_data, names)
    if (len(model_names) != MODEL_VARIABLE_COUNT
            or any(name in model_names for name in DRIVER_VARIABLES)):
        raise AssertionError(
            f"Expected {MODEL_VARIABLE_COUNT} model variables after Temp/HR/Resp/WBC removal"
        )
    active_scaler = e16._fit_scaler(reduced) if scaler is None else scaler
    prepared = e16._prepare(reduced, active_scaler)
    train_share, test_share = _share_fields(raw, policy_data, names)
    return prepared, active_scaler, {"train": train_share, "test": test_share}, model_names


def _model_checkpoint_path(
    model_root: Path, strength: str, seed: int, model_name: str
) -> Path:
    return model_root / strength / f"seed{seed}" / f"{model_name}.pt"


def _validate_model(model: Any, name: str) -> None:
    if (int(model.n_variables) != MODEL_VARIABLE_COUNT
            or int(model.max_hours) != 72):
        raise ValueError(
            f"Checkpoint {name} does not use {EXPERIMENT_NAME}'s "
            f"{MODEL_VARIABLE_COUNT}-variable, 72-hour input"
        )


def _fit_fresh_cached(
    kind: str,
    model_name: str,
    condition: str,
    seed: int,
    prepared: dict[str, np.ndarray],
    tensors: dict[str, Any],
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    *,
    max_epochs: int,
    device: Any,
    torch: Any,
    functional: Any,
    e21b: Any,
    gru_baseline: Any,
    e16: Any,
    e25: Any,
    part: int,
) -> tuple[Any, dict[str, Any], float]:
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        model, history, seconds = e21b._train_model(
            kind, seed=int(seed), n_variables=int(prepared["x"].shape[2]),
            n_static=int(prepared["static"].shape[1]), max_hours=e16.N_HOURS,
            tensors=tensors, train_indices=train_indices,
            validation_indices=validation_indices, batch_size=e25.BATCH_SIZE,
            max_epochs=max_epochs, patience=e25.PATIENCE,
            learning_rate=e25.LEARNING_RATE, device=device, torch=torch,
            functional=functional, GRUBaseline=gru_baseline,
        )
    history["fit_seconds"] = float(seconds)
    _validate_model(model, model_name)
    print(
        f"fit condition={condition} part={part} arm={model_name} seed={seed} "
        f"epochs={history['epochs_run']} seconds={seconds:.1f}", flush=True,
    )
    return model, history, float(seconds)


def _ensure_checkpoint_model(
    *,
    model_root: Path,
    strength: str,
    seed: int,
    model_name: str,
    kind: str,
    condition_label: str,
    prepared: dict[str, np.ndarray],
    tensors: dict[str, Any],
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    max_epochs: int,
    device: Any,
    torch: Any,
    functional: Any,
    e21b: Any,
    e16: Any,
    e25: Any,
    gru_baseline: Any,
    fit_tally: dict[str, int],
) -> tuple[Any, dict[str, Any]]:
    path = _model_checkpoint_path(model_root, strength, seed, model_name)
    if path.is_file():
        model, history = e25._load_checkpoint(path, kind, device, gru_baseline)
        _validate_model(model, model_name)
        return model, history
    model, history, seconds = _fit_fresh_cached(
        kind, model_name, condition_label, seed, prepared, tensors,
        train_indices, validation_indices, max_epochs=max_epochs, device=device,
        torch=torch, functional=functional, e21b=e21b,
        gru_baseline=gru_baseline, e16=e16, e25=e25, part=1,
    )
    history["fit_seconds"] = float(seconds)
    e25._save_checkpoint(path, model, kind, seed, history, e16)
    fit_tally["part1"] += 1
    return model, history


def _evaluate(
    model: Any,
    kind: str,
    prepared: dict[str, np.ndarray],
    indices: np.ndarray,
    *,
    e16: Any,
    e21b: Any,
    e25: Any,
    torch: Any,
    device: Any,
) -> dict[str, float]:
    labels, lengths, predictions, metrics = e25._evaluate(
        model, kind, prepared, indices, e16=e16, e21b=e21b,
        torch=torch, device=device,
    )
    valid = _valid_hour_mask(lengths, labels.shape[1])
    y = np.asarray(labels)[valid].astype(np.float64, copy=False)
    p = np.clip(np.asarray(predictions)[valid].astype(np.float64, copy=False), 1e-7, 1 - 1e-7)
    metrics["log loss"] = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))
    return metrics


def _make_run_row(
    *,
    condition: str,
    part: int,
    arm: str,
    k: int | str,
    draw: int,
    seed: int,
    evaluation: str,
    w: float | str,
    metrics: dict[str, float],
    n_fit: int,
    n_septic_test: int,
    epochs: int,
    seconds: float,
    kept_share_train: float,
    kept_share_test: float,
) -> dict[str, Any]:
    return {
        "condition": condition, "part": part, "arm": arm,
        "k": "" if k == "" else int(k), "draw": int(draw), "seed": int(seed),
        "eval": evaluation, "w": "" if w == "" else float(w),
        "AUROC": float(metrics["AUROC"]), "AUPRC": float(metrics["AUPRC"]),
        "log loss": float(metrics["log loss"]), "n fit patients": int(n_fit),
        "n septic patients": int(n_septic_test), "epochs": int(epochs),
        "seconds": float(seconds), "kept share train": float(kept_share_train),
        "kept share test": float(kept_share_test),
    }


def _append_evaluation(
    *,
    runs_path: Path,
    rows: list[dict[str, Any]],
    done: set[tuple[str, ...]],
    condition: str,
    arm: str,
    seed: int,
    evaluation: str,
    model: Any,
    kind: str,
    prepared: dict[str, np.ndarray],
    indices: np.ndarray,
    history: dict[str, Any],
    train_count: int,
    test_septic: int,
    shares: dict[str, float],
    torch: Any,
    e16: Any,
    e21b: Any,
    e25: Any,
    device: Any,
) -> None:
    eval_key = evaluation
    if _has_row(done, condition, 1, arm, "", 0, seed, eval_key):
        return
    metrics = _evaluate(
        model, kind, prepared, indices, e16=e16, e21b=e21b,
        e25=e25, torch=torch, device=device,
    )
    # The "w" column is kept for CSV compatibility; B-test evaluations record 1.0.
    row = _make_run_row(
        condition=condition, part=1, arm=arm, k="", draw=0, seed=seed,
        evaluation=evaluation, w=1.0, metrics=metrics, n_fit=train_count,
        n_septic_test=test_septic,
        epochs=int(history.get("epochs_run", history.get("epochs", 0))),
        seconds=float(history.get("fit_seconds", history.get("seconds", 0.0))),
        kept_share_train=shares["train"], kept_share_test=shares["test"],
    )
    _append_row(runs_path, rows, done, row)


def _append_cached_metric(
    *,
    runs_path: Path,
    rows: list[dict[str, Any]],
    done: set[tuple[str, ...]],
    condition: str,
    arm: str,
    seed: int,
    evaluation: str,
    metrics: dict[str, float],
    history: dict[str, Any],
    train_count: int,
    test_septic: int,
    shares: dict[str, float],
) -> None:
    if _has_row(done, condition, 1, arm, "", 0, seed, evaluation):
        return
    row = _make_run_row(
        condition=condition, part=1, arm=arm, k="", draw=0, seed=seed,
        evaluation=evaluation, w="", metrics=metrics, n_fit=train_count,
        n_septic_test=test_septic,
        epochs=int(history.get("epochs_run", history.get("epochs", 0))),
        seconds=float(history.get("fit_seconds", history.get("seconds", 0.0))),
        kept_share_train=shares["train"], kept_share_test=shares["test"],
    )
    _append_row(runs_path, rows, done, row)


def _ensure_strength_models(
    strength: str,
    *,
    raw: dict[str, np.ndarray],
    names: list[str],
    model_root: Path,
    seeds: tuple[int, ...],
    max_epochs: int,
    device: Any,
    torch: Any,
    functional: Any,
    e16: Any,
    e21b: Any,
    e25: Any,
    gru_baseline: Any,
    fit_tally: dict[str, int],
) -> dict[str, Any]:
    a_share = _a_train_share(raw, names, strength)
    a_prepared, scaler, shares, model_names = _prepare_policy(
        raw, names, strength, "A", a_share, e16,
    )
    if model_names != [name for name in names if name not in DRIVER_VARIABLES]:
        raise AssertionError("unexpected P19 model input layout")
    if a_prepared["x"].shape[2] != MODEL_VARIABLE_COUNT:
        raise AssertionError(
            f"A-policy prepared input does not have {MODEL_VARIABLE_COUNT} variables"
        )
    a_tensors = e21b._as_tensors(a_prepared, device, torch)
    train_indices = np.flatnonzero(raw["split"] == 0)
    validation_indices = np.flatnonzero(raw["split"] == 1)
    test_indices = np.flatnonzero(raw["split"] == 2)
    patient_y = e25._patient_septic(a_prepared["label"], a_prepared["length"])
    test_septic = int(patient_y[test_indices].sum())
    models_by_seed: dict[int, dict[str, tuple[Any, dict[str, Any]]]] = {}
    a_test_metrics: dict[int, dict[str, dict[str, float]]] = {}
    for seed in seeds:
        models: dict[str, tuple[Any, dict[str, Any]]] = {}
        models["gru_A"] = _ensure_checkpoint_model(
            model_root=model_root, strength=strength, seed=seed,
            model_name="gru_A", kind="gru",
            condition_label=f"{strength}_A", prepared=a_prepared,
            tensors=a_tensors, train_indices=train_indices,
            validation_indices=validation_indices, max_epochs=max_epochs,
            device=device, torch=torch, functional=functional, e21b=e21b,
            e16=e16, e25=e25,
            gru_baseline=gru_baseline, fit_tally=fit_tally,
        )
        models_by_seed[seed] = models
        a_test_metrics[seed] = {
            "gru_A": _evaluate(
                models["gru_A"][0], "gru", a_prepared, test_indices,
                e16=e16, e21b=e21b, e25=e25, torch=torch, device=device,
            ),
        }
    return {
        "a_share": float(a_share), "scaler": scaler, "models": models_by_seed,
        "a_test_metrics": a_test_metrics, "test_septic": test_septic,
        "train_count": int(len(train_indices)), "shares": shares,
    }


def _ensure_b_model(
    strength: str,
    policy: str,
    seed: int,
    *,
    model_root: Path,
    prepared: dict[str, np.ndarray],
    tensors: dict[str, Any],
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    max_epochs: int,
    device: Any,
    torch: Any,
    functional: Any,
    e16: Any,
    e21b: Any,
    e25: Any,
    gru_baseline: Any,
    fit_tally: dict[str, int],
) -> tuple[Any, dict[str, Any]]:
    model_name = f"gru_B_{policy}"
    return _ensure_checkpoint_model(
        model_root=model_root, strength=strength, seed=seed,
        model_name=model_name, kind="gru", condition_label=f"{strength}_{policy}",
        prepared=prepared, tensors=tensors, train_indices=train_indices,
        validation_indices=validation_indices, max_epochs=max_epochs,
        device=device, torch=torch, functional=functional, e21b=e21b,
        e16=e16, e25=e25,
        gru_baseline=gru_baseline, fit_tally=fit_tally,
    )


def _fit_part2_arm(
    arm: str,
    seed: int,
    source_model: Any,
    tensors: dict[str, Any],
    fit_indices: np.ndarray,
    validation_indices: np.ndarray,
    *,
    condition: str,
    k: int,
    draw: int,
    max_epochs: int,
    device: Any,
    torch: Any,
    functional: Any,
    e21b: Any,
    e23: Any,
    e25: Any,
) -> tuple[Any, int, float, int]:
    e18 = SimpleNamespace(
        BATCH_SIZE=e25.BATCH_SIZE, PATIENCE=e25.PATIENCE,
        LEARNING_RATE=e25.LEARNING_RATE,
    )
    model, epochs, seconds, fitted = e23._fit_initialized_gru(
        source_model, tensors, fit_indices, validation_indices,
        arm=arm, seed=int(seed), e18=e18, e21=e21b,
        torch=torch, functional=functional, device=device,
        max_epochs=max_epochs,
    )
    _validate_model(model, arm)
    print(
        f"fit condition={condition} part=2 arm={arm} k={k} draw={draw} "
        f"seed={seed} epochs={epochs} seconds={float(seconds):.1f}", flush=True,
    )
    return model, int(epochs), float(seconds), int(fitted)


def _run_part2(
    strength: str,
    policy: str,
    *,
    strength_state: dict[str, Any],
    prepared: dict[str, np.ndarray],
    tensors: dict[str, Any],
    shares: dict[str, float],
    raw: dict[str, np.ndarray],
    runs_path: Path,
    rows: list[dict[str, Any]],
    done: set[tuple[str, ...]],
    seeds: tuple[int, ...],
    k_values: tuple[int, ...],
    draws: tuple[int, ...],
    max_epochs: int,
    fit_tally: dict[str, int],
    device: Any,
    torch: Any,
    functional: Any,
    e16: Any,
    e21b: Any,
    e23: Any,
    e25: Any,
) -> None:
    condition = _condition_name(strength, policy)
    train_indices = np.flatnonzero(raw["split"] == 0)
    validation_indices = np.flatnonzero(raw["split"] == 1)
    test_indices = np.flatnonzero(raw["split"] == 2)
    patient_y = e25._patient_septic(prepared["label"], prepared["length"])
    prevalence = float(np.mean(patient_y[train_indices]))
    test_septic = int(patient_y[test_indices].sum())
    train_count = len(train_indices)
    for k in k_values:
        for draw in draws:
            sample_seed = SAMPLE_SEED + STRENGTHS.index(strength) * 10000 + 100 * k + draw
            _selected, fit_indices, validation_sample = e23._draw_subsample(
                patient_y, train_indices, k, prevalence, sample_seed,
            )
            for seed in seeds:
                source_gru = strength_state["models"][seed]["gru_A"][0]
                for arm in PART2_ARMS:
                    if _has_row(done, condition, 2, arm, k, draw, seed, "B_test"):
                        continue
                    model, epochs, seconds, fitted = _fit_part2_arm(
                        arm, seed, source_gru, tensors, fit_indices,
                        validation_sample, condition=condition, k=k, draw=draw,
                        max_epochs=max_epochs, device=device, torch=torch,
                        functional=functional, e21b=e21b, e23=e23, e25=e25,
                    )
                    fit_tally["part2"] += 1
                    metrics = _evaluate(
                        model, "gru", prepared, test_indices,
                        e16=e16, e21b=e21b, e25=e25, torch=torch, device=device,
                    )
                    row = _make_run_row(
                        condition=condition, part=2, arm=arm, k=k, draw=draw,
                        seed=seed, evaluation="B_test", w="", metrics=metrics,
                        n_fit=fitted, n_septic_test=test_septic, epochs=epochs,
                        seconds=seconds, kept_share_train=shares["train"],
                        kept_share_test=shares["test"],
                    )
                    _append_row(runs_path, rows, done, row)


def _process_condition(
    strength: str,
    policy: str,
    *,
    strength_cache: dict[str, dict[str, Any]],
    raw: dict[str, np.ndarray],
    names: list[str],
    model_root: Path,
    runs_path: Path,
    rows: list[dict[str, Any]],
    done: set[tuple[str, ...]],
    seeds: tuple[int, ...],
    k_values: tuple[int, ...],
    draws: tuple[int, ...],
    max_epochs: int,
    include_part2: bool,
    fit_tally: dict[str, int],
    device: Any,
    torch: Any,
    functional: Any,
    e16: Any,
    e21b: Any,
    e23: Any,
    e25: Any,
    gru_baseline: Any,
) -> None:
    if strength not in strength_cache:
        strength_cache[strength] = _ensure_strength_models(
            strength, raw=raw, names=names, model_root=model_root, seeds=seeds,
            max_epochs=max_epochs, device=device, torch=torch, functional=functional,
            e16=e16, e21b=e21b, e25=e25,
            gru_baseline=gru_baseline, fit_tally=fit_tally,
        )
    state = strength_cache[strength]
    prepared, _scaler, shares, model_names = _prepare_policy(
        raw, names, strength, policy, state["a_share"], e16, scaler=state["scaler"],
    )
    if model_names != [name for name in names if name not in DRIVER_VARIABLES]:
        raise AssertionError(
            f"{EXPERIMENT_NAME} model variable order changed after policy application"
        )
    tensors = e21b._as_tensors(prepared, device, torch)
    train_indices = np.flatnonzero(raw["split"] == 0)
    validation_indices = np.flatnonzero(raw["split"] == 1)
    test_indices = np.flatnonzero(raw["split"] == 2)
    patient_y = e25._patient_septic(prepared["label"], prepared["length"])
    test_septic = int(patient_y[test_indices].sum())
    condition = _condition_name(strength, policy)
    train_count = len(train_indices)

    for seed in seeds:
        gru_a, gru_a_history = state["models"][seed]["gru_A"]
        _append_cached_metric(
            runs_path=runs_path, rows=rows, done=done, condition=condition,
            arm="gru_A", seed=seed, evaluation="A_test",
            metrics=state["a_test_metrics"][seed]["gru_A"],
            history=gru_a_history, train_count=train_count,
            test_septic=state["test_septic"], shares=shares,
        )
        b_model, b_history = _ensure_b_model(
            strength, policy, seed, model_root=model_root, prepared=prepared,
            tensors=tensors, train_indices=train_indices,
            validation_indices=validation_indices, max_epochs=max_epochs,
            device=device, torch=torch, functional=functional, e16=e16,
            e21b=e21b, e25=e25,
            gru_baseline=gru_baseline, fit_tally=fit_tally,
        )
        _append_evaluation(
            runs_path=runs_path, rows=rows, done=done, condition=condition,
            arm="gru_A", seed=seed, evaluation="B_test",
            model=gru_a, kind="gru", prepared=prepared,
            indices=test_indices, history=gru_a_history,
            train_count=train_count, test_septic=test_septic, shares=shares,
            torch=torch, e16=e16, e21b=e21b, e25=e25, device=device,
        )
        _append_evaluation(
            runs_path=runs_path, rows=rows, done=done, condition=condition,
            arm="gru_B", seed=seed, evaluation="B_test", model=b_model,
            kind="gru", prepared=prepared, indices=test_indices,
            history=b_history, train_count=train_count, test_septic=test_septic,
            shares=shares, torch=torch, e16=e16, e21b=e21b, e25=e25,
            device=device,
        )
    if include_part2:
        _run_part2(
            strength, policy, strength_state=state, prepared=prepared,
            tensors=tensors, shares=shares, raw=raw, runs_path=runs_path,
            rows=rows, done=done, seeds=seeds, k_values=k_values,
            draws=draws, max_epochs=max_epochs, fit_tally=fit_tally,
            device=device, torch=torch, functional=functional, e16=e16,
            e21b=e21b, e23=e23, e25=e25,
        )


def _float(row: Mapping[str, Any], field: str) -> float:
    return float(row[field])


def _mean(values: list[float]) -> float | None:
    finite = [float(value) for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def _metric_summary(values: list[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, float | None]:
    return {field: _mean([float(value[field]) for value in values]) for field in fields}


def _summary(
    runs_path: Path,
    summary_path: Path,
    *,
    smoke: bool,
    part: str,
    part1_conditions: tuple[tuple[str, str], ...],
    part2_conditions: tuple[tuple[str, str], ...],
    seeds: tuple[int, ...],
    k_values: tuple[int, ...],
    draws: tuple[int, ...],
    design_fits: dict[str, int],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    rows, _done = _load_rows(runs_path)
    indexed: dict[tuple[str, str, str, str, str, str, str], dict[str, str]] = {}
    for row in rows:
        indexed[(
            _canonical(row["condition"]), _canonical(row["part"]),
            _canonical(row["arm"]), _canonical(row["k"]), _canonical(row["draw"]),
            _canonical(row["seed"]), _canonical(row["eval"]),
        )] = row

    def get(condition: str, part_number: int, arm: str, k: int | str,
            draw: int, seed: int, evaluation: str) -> dict[str, str] | None:
        return indexed.get((condition, str(part_number), arm, _canonical(k),
                            str(draw), str(seed), evaluation))

    metrics_fields = ("AUROC", "AUPRC", "log loss")
    part1_summary: dict[str, Any] = {}
    for strength, policy in part1_conditions:
        condition = _condition_name(strength, policy)
        seed_details: list[dict[str, Any]] = []
        shares_train: list[float] = []
        shares_test: list[float] = []
        for seed in seeds:
            gru_a_a = get(condition, 1, "gru_A", "", 0, seed, "A_test")
            gru_a_b = get(condition, 1, "gru_A", "", 0, seed, "B_test")
            gru_b_b = get(condition, 1, "gru_B", "", 0, seed, "B_test")
            if any(row is None for row in (gru_a_a, gru_a_b, gru_b_b)):
                continue
            details = {
                "seed": seed,
                "information_loss": {
                    "AUROC": _float(gru_a_a, "AUROC") - _float(gru_b_b, "AUROC"),
                    "AUPRC": _float(gru_a_a, "AUPRC") - _float(gru_b_b, "AUPRC"),
                    "log_loss": _float(gru_b_b, "log loss") - _float(gru_a_a, "log loss"),
                },
                "mismatch_loss": {
                    "AUROC": _float(gru_b_b, "AUROC") - _float(gru_a_b, "AUROC"),
                    "AUPRC": _float(gru_b_b, "AUPRC") - _float(gru_a_b, "AUPRC"),
                    "log_loss": _float(gru_a_b, "log loss") - _float(gru_b_b, "log loss"),
                },
            }
            seed_details.append(details)
            shares_train.append(_float(gru_a_b, "kept share train"))
            shares_test.append(_float(gru_a_b, "kept share test"))
        part1_summary[condition] = {
            "n_seeds": len(seed_details),
            "means_over_seeds": {
                "information_loss": {
                    metric: _mean([item["information_loss"][metric] for item in seed_details])
                    for metric in ("AUROC", "AUPRC", "log_loss")
                },
                "mismatch_loss": {
                    metric: _mean([item["mismatch_loss"][metric] for item in seed_details])
                    for metric in ("AUROC", "AUPRC", "log_loss")
                },
            },
            "kept_lab_share": {
                "train": _mean(shares_train), "test": _mean(shares_test),
            },
            "seed_details": seed_details,
        }

    part2_summary: dict[str, Any] = {}
    for strength, policy in part2_conditions:
        condition = _condition_name(strength, policy)
        by_k: dict[str, Any] = {}
        for k in k_values:
            by_arm: dict[str, Any] = {}
            for arm in PART2_ARMS:
                arm_rows: list[dict[str, str]] = []
                recoveries: list[float] = []
                for seed in seeds:
                    base = get(condition, 1, "gru_A", "", 0, seed, "B_test")
                    ceiling = get(condition, 1, "gru_B", "", 0, seed, "B_test")
                    for draw in draws:
                        row = get(condition, 2, arm, k, draw, seed, "B_test")
                        if row is None:
                            continue
                        arm_rows.append(row)
                        if base is not None and ceiling is not None:
                            gap = _float(ceiling, "AUROC") - _float(base, "AUROC")
                            if abs(gap) > 1e-12:
                                recoveries.append((_float(row, "AUROC") - _float(base, "AUROC")) / gap)
                if arm_rows:
                    by_arm[arm] = {
                        "n_runs": len(arm_rows),
                        "mean_metrics": {
                            field: _mean([_float(row, field) for row in arm_rows])
                            for field in metrics_fields
                        },
                        "share_mismatch_recovered_mean": _mean(recoveries),
                        "n_recovery_values": len(recoveries),
                    }
            by_k[str(k)] = by_arm
        part2_summary[condition] = by_k

    n_variables = MODEL_VARIABLE_COUNT
    value_end = n_variables
    mask_end = 2 * n_variables
    testing_end = 3 * n_variables
    time_end = testing_end + 1
    static_end = time_end + 6
    result = {
        "experiment": EXPERIMENT_NAME,
        "smoke": bool(smoke),
        "part_requested": part,
        "data": metadata,
        "model_input": {
            "variables": n_variables,
            "removed_after_policy": list(DRIVER_VARIABLES),
            "gradient_mask_layout": {
                "value_locf": f"0:{value_end}",
                "measurement_mask": f"{value_end}:{mask_end}",
                "time_since_test_delta": f"{mask_end}:{testing_end}",
                "time": f"{testing_end}:{time_end}",
                "static": f"{time_end}:{static_end}",
                "ft_testing_columns": f"{value_end}:{testing_end}",
                "ft_values_columns": f"0:{value_end}",
            },
        },
        "fit_design_counts": design_fits,
        "run_rows": len(rows),
        "part1": part1_summary,
        "part2": part2_summary,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return result


def _part1_conditions(smoke: bool) -> tuple[tuple[str, str], ...]:
    if smoke:
        return (("strong", "flipped"), ("strong", "same"))
    rest = tuple(
        (strength, policy)
        for strength in ("moderate", "strong", "none")
        for policy in B_POLICIES
        if (strength, policy) != ("strong", "flipped")
    )
    return (("strong", "flipped"), *rest)


def _run(device_name: str, threads: int, smoke: bool, part: str) -> tuple[Path, Path]:
    import torch
    from torch.nn import functional as F

    import data_utils as e16_run
    import train_utils as e21b
    import finetune_utils as e23
    import e25_sepsis_fixes as e25
    from gru_baseline import GRUBaseline

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(int(threads))
    torch.set_num_interop_threads(1)

    raw, names, metadata = _load_pooled_data(smoke=smoke)
    seeds = MODEL_SEEDS[:1] if smoke else MODEL_SEEDS
    k_values = (25,) if smoke else K_VALUES
    draws = (1,) if smoke else DRAWS
    max_epochs = 2 if smoke else e25.MAX_EPOCHS
    prefix = EXPERIMENT_NAME.lower() + ("_smoke" if smoke else "")
    runs_path = PILOT / "analysis" / f"{prefix}_runs.csv"
    summary_path = PILOT / "analysis" / f"{prefix}_summary.json"
    result_root = ROOT / "results" / EXPERIMENT_NAME / ("smoke" if smoke else "")
    model_root = result_root / "models"
    rows, done = _load_rows(runs_path)
    strength_cache: dict[str, dict[str, Any]] = {}
    fit_tally = {"part1": 0, "part2": 0}
    all_part1 = _part1_conditions(smoke)
    part2_conditions = (PART2_CONDITIONS[0],) if smoke else PART2_CONDITIONS

    def process(condition: tuple[str, str], include_part2: bool) -> None:
        _process_condition(
            condition[0], condition[1], strength_cache=strength_cache,
            raw=raw, names=names, model_root=model_root, runs_path=runs_path,
            rows=rows, done=done, seeds=seeds, k_values=k_values, draws=draws,
            max_epochs=max_epochs, include_part2=include_part2,
            fit_tally=fit_tally, device=device, torch=torch, functional=F,
            e16=e16_run, e21b=e21b, e23=e23, e25=e25,
            gru_baseline=GRUBaseline,
        )

    if part == "1":
        for condition in all_part1:
            process(condition, False)
    elif part == "2":
        for condition in part2_conditions:
            process(condition, True)
    else:
        first = ("strong", "flipped")
        process(first, True)
        if smoke:
            for condition in all_part1:
                if condition != first:
                    process(condition, False)
        else:
            second_part2 = ("moderate", "flipped")
            for condition in all_part1:
                if condition not in (first, second_part2):
                    process(condition, False)
            process(second_part2, True)

    # Source models: gru_A per strength and seed; controls: gru_B per condition and seed.
    design_fits = {
        "part1": (3 if smoke else 30),
        "part2": (len(PART2_ARMS) if smoke else 48 * len(PART2_ARMS)),
        "part1_source_models": (1 if smoke else 6),
        "part1_gru_B_controls": (2 if smoke else 24),
    }
    summary = _summary(
        runs_path, summary_path, smoke=smoke, part=part,
        part1_conditions=all_part1,
        part2_conditions=part2_conditions if part == "2" or part == "all" else (),
        seeds=seeds, k_values=k_values, draws=draws,
        design_fits=design_fits, metadata=metadata,
    )
    print(
        f"{EXPERIMENT_NAME} complete "
        f"rows={summary['run_rows']} fits_design=part1:{design_fits['part1']} "
        f"part2:{design_fits['part2']} fits_this_run=part1:{fit_tally['part1']} "
        f"part2:{fit_tally['part2']} "
        f"runs={runs_path.relative_to(ROOT)} summary={summary_path.relative_to(ROOT)}",
        flush=True,
    )
    n_variables = MODEL_VARIABLE_COUNT
    value_end = n_variables
    mask_end = 2 * n_variables
    testing_end = 3 * n_variables
    static_end = testing_end + 1 + 6
    print(
        f"Gradient-mask layout ({n_variables} variables): values 0:{value_end}, "
        f"mask {value_end}:{mask_end}, time-since-test/delta {mask_end}:{testing_end}; "
        f"ft_testing_k={value_end}:{testing_end}, ft_values_k=0:{value_end}; "
        f"time={testing_end}, static={testing_end + 1}:{static_end}.",
        flush=True,
    )
    return runs_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    parser.add_argument("--threads", type=int, default=4, help="Torch CPU threads")
    parser.add_argument("--smoke", action="store_true",
                        help="600 pooled patients, two epochs, one seed, k=25 and one draw")
    parser.add_argument("--part", choices=("1", "2", "all"), default="all")
    parser.add_argument("--policy-check", action="store_true",
                        help="Run NumPy-only P19 policy and invariant checks")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.policy_check:
        _policy_check(smoke=args.smoke)
        return
    _run(args.device, args.threads, args.smoke, args.part)


if __name__ == "__main__":
    main()
