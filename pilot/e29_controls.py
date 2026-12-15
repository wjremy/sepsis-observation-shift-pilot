"""E29: controls for E26s.

Part 1: policy controls (rate-matched flip, doubled rate, routine to selective).
Part 2: parameter-matched fine-tuning arms under the strong flip.
Part 3: an assay shift on six labs.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

import e26_sepsis_imposed as e26
import finetune_utils as e23


PILOT = Path(__file__).resolve().parent  # pilot/: analysis outputs
ROOT = PILOT.parent  # repo root: data/ and results/ (model checkpoints)
MODEL_SEEDS = (26101, 26102)
K_VALUES = (25, 50, 100, 200)
DRAWS = (1, 2, 3)
SAMPLE_SEED = 260260
E29_POLICY_SEED = 29029
P_LO = 0.05
ASSAY_VARIABLES = (
    "Lactate", "Creatinine", "BUN", "Platelets", "HCO3", "Bilirubin_total",
)
PART2_NEW_ARMS = ("ft_mask_k", "ft_delta_k", "ft_rand2d_k")
PART2_COMPARE_ARMS = ("ft_testing_k", "ft_values_k", *PART2_NEW_ARMS)
PART3_ARMS = ("ft_testing_k", "ft_values_k", "ft_mask_k", "ft_full_k", "ft_out_k")
RUN_COLUMNS = e26.RUN_COLUMNS
KEY_COLUMNS = e26.KEY_COLUMNS


def _active(smoke: bool) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int]:
    if smoke:
        return MODEL_SEEDS[:1], (25,), (1,), 2
    import e25_sepsis_fixes as e25

    return MODEL_SEEDS, K_VALUES, DRAWS, e25.MAX_EPOCHS


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _reset_runs(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=RUN_COLUMNS).writeheader()


def _append(path: Path, rows: list[dict[str, Any]], done: set[tuple[str, ...]],
            row: dict[str, Any]) -> None:
    e26._append_row(path, rows, done, row)


def _append_eval(
    *, path: Path, rows: list[dict[str, Any]], done: set[tuple[str, ...]],
    condition: str, part: int, arm: str, seed: int, evaluation: str,
    model: Any, prepared: dict[str, np.ndarray], indices: np.ndarray, w: float,
    history: Mapping[str, Any], n_fit: int, test_septic: int,
    shares: dict[str, float], e16: Any, e21b: Any, e25: Any,
    torch: Any, device: Any,
) -> None:
    if e26._has_row(done, condition, part, arm, "", 0, seed, evaluation):
        return
    metrics = e26._evaluate(
        model, "gru", prepared, indices, e16=e16, e21b=e21b,
        e25=e25, torch=torch, device=device,
    )
    row = e26._make_run_row(
        condition=condition, part=part, arm=arm, k="", draw=0, seed=seed,
        evaluation=evaluation, w=w, metrics=metrics, n_fit=n_fit,
        n_septic_test=test_septic,
        epochs=int(history.get("epochs_run", history.get("epochs", 0))),
        seconds=float(history.get("fit_seconds", history.get("seconds", 0.0))),
        kept_share_train=shares["train"], kept_share_test=shares["test"],
    )
    _append(path, rows, done, row)


def _append_finetune(
    *, path: Path, rows: list[dict[str, Any]], done: set[tuple[str, ...]],
    condition: str, part: int, arm: str, k: int, draw: int, seed: int,
    model: Any, prepared: dict[str, np.ndarray], test_indices: np.ndarray,
    n_fit: int, test_septic: int, epochs: int, seconds: float,
    shares: dict[str, float], e16: Any, e21b: Any, e25: Any,
    torch: Any, device: Any,
) -> None:
    if e26._has_row(done, condition, part, arm, k, draw, seed, "B_test"):
        return
    metrics = e26._evaluate(
        model, "gru", prepared, test_indices, e16=e16,
        e21b=e21b, e25=e25, torch=torch, device=device,
    )
    row = e26._make_run_row(
        condition=condition, part=part, arm=arm, k=k, draw=draw,
        seed=seed, evaluation="B_test", w="", metrics=metrics,
        n_fit=n_fit, n_septic_test=test_septic, epochs=epochs,
        seconds=seconds, kept_share_train=shares["train"],
        kept_share_test=shares["test"],
    )
    _append(path, rows, done, row)


def _policy_rng(condition_code: int, split_id: int) -> np.random.Generator:
    return np.random.default_rng(E29_POLICY_SEED + 100 * condition_code + split_id)


def _custom_policy_data(
    raw: dict[str, np.ndarray], names: list[str], *, mode: str,
    a_share: float, condition_code: int, a_factor: float | None = None,
) -> dict[str, np.ndarray]:
    """Apply one E29 policy using independent draws for each measured lab cell."""
    if mode not in ("flipped_ratematched", "rate_double", "routine"):
        raise ValueError(f"Unknown E29 policy mode {mode!r}")
    result = dict(raw)
    result["x"] = raw["x"].copy()
    result["m"] = raw["m"].copy()
    lab_columns = [e26._variable_indices(names)[name] for name in e26._lab_variables(names)]
    worry_all = e26._worrying_hours(raw["x"], raw["m"], names)
    p_lo = e26.LO_PROBABILITY["strong"]
    for split_id in (0, 1, 2):
        indices = np.flatnonzero(raw["split"] == split_id)
        lab_mask = np.asarray(raw["m"][indices][:, :, lab_columns], dtype=bool)
        measured_count = int(lab_mask.sum())
        rng = _policy_rng(condition_code, split_id)
        draws = rng.random(measured_count)
        worry_cells = np.broadcast_to(
            worry_all[indices, :, None], lab_mask.shape
        )[lab_mask]
        if mode == "routine":
            probabilities = np.full(measured_count, float(a_share), dtype=np.float64)
        elif mode == "rate_double":
            probabilities = np.where(worry_cells, 1.0, min(1.0, 2.0 * p_lo))
        else:
            if a_factor is None:
                raise ValueError("rate-matched flipped policy requires a factor")
            probabilities = np.where(worry_cells, a_factor * p_lo, a_factor)
        keep_vector = draws < probabilities
        keep = np.zeros(lab_mask.shape, dtype=bool)
        keep[lab_mask] = keep_vector
        deleted = lab_mask & ~keep
        selected_x = result["x"][indices].copy()
        selected_m = result["m"][indices].copy()
        x_view = selected_x[:, :, lab_columns].copy()
        m_view = selected_m[:, :, lab_columns].copy()
        x_view[deleted] = np.nan
        m_view[deleted] = 0
        selected_x[:, :, lab_columns] = x_view
        selected_m[:, :, lab_columns] = m_view
        result["x"][indices] = selected_x
        result["m"][indices] = selected_m
    return result


def _rate_match_factor(
    raw: dict[str, np.ndarray], names: list[str], a_share: float,
) -> tuple[float, int, int]:
    """Match expected B kept count to A's realized strong-A training share."""
    train = np.flatnonzero(raw["split"] == 0)
    lab_columns = [e26._variable_indices(names)[name] for name in e26._lab_variables(names)]
    measured = np.asarray(raw["m"][train][:, :, lab_columns], dtype=bool)
    denominator = int(measured.sum())
    target = int(round(a_share * denominator))
    worry = e26._worrying_hours(raw["x"][train], raw["m"][train], names)
    worry_cells = np.broadcast_to(worry[:, :, None], measured.shape)[measured]
    n_worry = int(worry_cells.sum())
    n_nonworry = denominator - n_worry
    expected_flipped_count_at_a1 = n_nonworry + P_LO * n_worry
    factor = float((a_share * denominator) / expected_flipped_count_at_a1)
    if not 0.0 <= factor <= 1.0:
        raise ValueError(f"Rate-matching factor a={factor:.6f} is outside [0, 1]")
    return factor, target, denominator


def _prepare_data(
    data: dict[str, np.ndarray], names: list[str], scaler: dict[str, np.ndarray],
    e16: Any,
) -> tuple[dict[str, np.ndarray], list[str]]:
    reduced, model_names = e26._remove_driver_inputs(data, names)
    if model_names != [name for name in names if name not in e26.DRIVER_VARIABLES]:
        raise AssertionError("E29 model input order changed")
    prepared = e16._prepare(reduced, scaler)
    return prepared, model_names


def _shift_assay_values(
    data: dict[str, np.ndarray], names: list[str], scaler: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Add one A-training SD in raw cache scale before standardization/clipping."""
    variable_index = e26._variable_indices(names)
    model_names = [name for name in names if name not in e26.DRIVER_VARIABLES]
    model_index = e26._variable_indices(model_names)
    missing = [name for name in ASSAY_VARIABLES if name not in variable_index]
    if missing:
        raise ValueError(f"E29 assay labs are absent from the E16 cache: {missing}")
    shifted = dict(data)
    shifted["x"] = np.array(data["x"], copy=True)
    for name in ASSAY_VARIABLES:
        j = variable_index[name]
        observed = np.asarray(data["m"][:, :, j], dtype=bool)
        shifted["x"][:, :, j][observed] += float(scaler["scale"][model_index[name]])
    return shifted


def _ensure_model(
    *, model_name: str, path: Path, preferred_path: Path | None,
    prepared: dict[str, np.ndarray], tensors: dict[str, Any],
    train_indices: np.ndarray, validation_indices: np.ndarray, seed: int,
    max_epochs: int, device: Any, torch: Any, functional: Any,
    e16: Any, e21b: Any, e25: Any, gru_baseline: Any,
    fit_tally: dict[str, int], tally_key: str,
) -> tuple[Any, dict[str, Any], str]:
    if preferred_path is not None and preferred_path.is_file():
        model, history = e25._load_checkpoint(
            preferred_path, "gru", device, gru_baseline,
        )
        e26._validate_model(model, model_name)
        print(f"reused E26s checkpoint: {preferred_path.relative_to(ROOT)}", flush=True)
        return model, history, str(preferred_path.relative_to(ROOT))
    if path.is_file():
        model, history = e25._load_checkpoint(path, "gru", device, gru_baseline)
        e26._validate_model(model, model_name)
        return model, history, str(path.relative_to(ROOT))
    with contextlib.redirect_stdout(io.StringIO()):
        model, history, seconds = e21b._train_model(
            "gru", seed=int(seed), n_variables=int(prepared["x"].shape[2]),
            n_static=int(prepared["static"].shape[1]), max_hours=e16.N_HOURS,
            tensors=tensors, train_indices=train_indices,
            validation_indices=validation_indices, batch_size=e25.BATCH_SIZE,
            max_epochs=max_epochs, patience=e25.PATIENCE,
            learning_rate=e25.LEARNING_RATE, device=device, torch=torch,
            functional=functional, GRUBaseline=gru_baseline,
        )
    history["fit_seconds"] = float(seconds)
    e26._validate_model(model, model_name)
    e25._save_checkpoint(path, model, "gru", seed, history, e16)
    fit_tally[tally_key] += 1
    print(
        f"fit E29 model={model_name} seed={seed} epochs={history['epochs_run']} "
        f"seconds={seconds:.1f} saved={path.relative_to(ROOT)}", flush=True,
    )
    return model, history, str(path.relative_to(ROOT))


def _source_state(
    raw: dict[str, np.ndarray], names: list[str], *, smoke: bool,
    max_epochs: int, device: Any, torch: Any, functional: Any,
    e16: Any, e21b: Any, e25: Any, gru_baseline: Any,
    fit_tally: dict[str, int],
) -> dict[str, Any]:
    a_share = e26._a_train_share(raw, names, "strong")
    a_prepared, scaler, shares, _model_names = e26._prepare_policy(
        raw, names, "strong", "A", a_share, e16,
    )
    tensors = e21b._as_tensors(a_prepared, device, torch)
    train = np.flatnonzero(raw["split"] == 0)
    validation = np.flatnonzero(raw["split"] == 1)
    test = np.flatnonzero(raw["split"] == 2)
    result_root = ROOT / "results" / "E29" / ("smoke" if smoke else "")
    e26s_root = ROOT / "results" / "E26s" / ("smoke" if smoke else "") / "models"
    source_models: dict[int, dict[str, tuple[Any, dict[str, Any]]]] = {}
    provenance: dict[str, dict[str, str]] = {}
    for seed in (MODEL_SEEDS[:1] if smoke else MODEL_SEEDS):
        name = "gru_A"
        preferred = e26s_root / "strong" / f"seed{seed}" / f"{name}.pt"
        destination = result_root / "models" / "strong" / f"seed{seed}" / f"{name}.pt"
        model, history, source = _ensure_model(
            model_name=name, path=destination,
            preferred_path=preferred, prepared=a_prepared, tensors=tensors,
            train_indices=train, validation_indices=validation, seed=seed,
            max_epochs=max_epochs, device=device, torch=torch,
            functional=functional, e16=e16, e21b=e21b, e25=e25,
            gru_baseline=gru_baseline,
            fit_tally=fit_tally, tally_key="source_models",
        )
        source_models[seed] = {name: (model, history)}
        provenance[f"{seed}_{name}"] = {
            "checkpoint": source,
            "origin": "results/E26s" if preferred.is_file() else "results/E29",
        }
    patient_y = e25._patient_septic(a_prepared["label"], a_prepared["length"])
    return {
        "a_share": float(a_share), "a_prepared": a_prepared,
        "scaler": scaler, "shares": shares, "tensors": tensors,
        "models": source_models, "train": train, "validation": validation,
        "test": test, "patient_y": patient_y,
        "test_septic": int(patient_y[test].sum()), "train_count": int(len(train)),
        "provenance": provenance,
    }


def _ensure_b_control(
    condition: str, prepared: dict[str, np.ndarray], tensors: dict[str, Any],
    train: np.ndarray, validation: np.ndarray, seed: int, *, smoke: bool,
    max_epochs: int, device: Any, torch: Any, functional: Any,
    e16: Any, e21b: Any, e25: Any, gru_baseline: Any,
    fit_tally: dict[str, int], tally_key: str,
) -> tuple[Any, dict[str, Any]]:
    result_root = ROOT / "results" / "E29" / ("smoke" if smoke else "")
    path = result_root / condition / f"seed{seed}" / "gru_B.pt"
    model, history, _ = _ensure_model(
        model_name=f"gru_B_{condition}", path=path,
        preferred_path=None, prepared=prepared, tensors=tensors,
        train_indices=train, validation_indices=validation, seed=seed,
        max_epochs=max_epochs, device=device, torch=torch,
        functional=functional, e16=e16, e21b=e21b, e25=e25,
        gru_baseline=gru_baseline,
        fit_tally=fit_tally, tally_key=tally_key,
    )
    return model, history


def _condition_shares(
    raw: dict[str, np.ndarray], data: dict[str, np.ndarray], names: list[str],
) -> dict[str, float]:
    train, test = e26._share_fields(raw, data, names)
    return {"train": float(train), "test": float(test)}


def _print_share(condition: str, label: str, shares: dict[str, float]) -> None:
    print(
        f"kept lab share condition={condition} policy={label} "
        f"train={shares['train']:.6f} test={shares['test']:.6f}", flush=True,
    )


def _run_part1(
    *, raw: dict[str, np.ndarray], names: list[str], source: dict[str, Any],
    runs_path: Path, rows: list[dict[str, Any]], done: set[tuple[str, ...]],
    smoke: bool, max_epochs: int, device: Any, torch: Any, functional: Any,
    e16: Any, e21b: Any, e25: Any, gru_baseline: Any,
    fit_tally: dict[str, int], seeds: tuple[int, ...],
) -> dict[str, Any]:
    train, validation, test = source["train"], source["validation"], source["test"]
    a_share, scaler = source["a_share"], source["scaler"]
    a_prepared = source["a_prepared"]
    original_a = e26._policy_data(raw, names, "strong", "A", a_share)
    flipped = e26._policy_data(raw, names, "strong", "flipped", a_share)
    factor, target_count, denominator = _rate_match_factor(raw, names, a_share)
    ratematched = _custom_policy_data(
        raw, names, mode="flipped_ratematched", a_share=a_share,
        condition_code=1, a_factor=factor,
    )
    doubled = _custom_policy_data(
        raw, names, mode="rate_double", a_share=a_share, condition_code=2,
    )
    routine_a = _custom_policy_data(
        raw, names, mode="routine", a_share=a_share, condition_code=3,
    )
    routine_reduced, _routine_names = e26._remove_driver_inputs(routine_a, names)
    routine_scaler = e16._fit_scaler(routine_reduced)
    routine_a_prepared = e16._prepare(routine_reduced, routine_scaler)
    routine_shares = _condition_shares(raw, routine_a, names)
    routine_tensors = e21b._as_tensors(routine_a_prepared, device, torch)
    policy_data = {
        "strong_flipped": flipped,
        "strong_flipped_ratematched": ratematched,
        "strong_rate_double": doubled,
        "routine_to_selective": original_a,
    }
    prepared_by_condition: dict[str, dict[str, np.ndarray]] = {}
    share_by_condition: dict[str, dict[str, float]] = {}
    for condition, data in policy_data.items():
        active_scaler = routine_scaler if condition == "routine_to_selective" else scaler
        prepared_by_condition[condition], _ = _prepare_data(data, names, active_scaler, e16)
        share_by_condition[condition] = _condition_shares(raw, data, names)
        _print_share(condition, condition, share_by_condition[condition])
    _print_share("routine_to_selective", "routine source A_prime", routine_shares)
    print(
        f"rate-matching factor a={factor:.10f}; target A kept lab cells="
        f"{target_count}/{denominator}; "
        "a=(A strong-A kept share * measured cells)/(nonworry cells + "
        "p_lo*worry cells), matching expected B and observed A training shares.",
        flush=True,
    )

    policy_specs = (
        ("strong_flipped_ratematched", "gru_A", "strong_flipped_ratematched", False),
        ("strong_flipped_ratematched", "gru_B", "strong_flipped_ratematched", True),
        ("strong_rate_double", "gru_A", "strong_rate_double", False),
        ("strong_rate_double", "gru_B", "strong_rate_double", True),
    )
    for seed in seeds:
        source_gru, source_history = source["models"][seed]["gru_A"]
        for condition, arm, data_condition, is_control in policy_specs:
            prepared = prepared_by_condition[data_condition]
            tensors = e21b._as_tensors(prepared, device, torch)
            shares = share_by_condition[data_condition]
            if is_control:
                model, history = _ensure_b_control(
                    condition, prepared, tensors, train, validation, seed,
                    smoke=smoke, max_epochs=max_epochs, device=device,
                    torch=torch, functional=functional, e16=e16, e21b=e21b,
                    e25=e25, gru_baseline=gru_baseline,
                    fit_tally=fit_tally, tally_key="part1",
                )
            else:
                model, history = source_gru, source_history
            _append_eval(
                path=runs_path, rows=rows, done=done, condition=condition,
                part=1, arm=arm, seed=seed, evaluation="A_test",
                model=model if condition == "strong_same_assay" and is_control else source_gru,
                prepared=source["a_prepared"] if condition != "routine_to_selective" else routine_a_prepared,
                indices=test, w=1.0, history=source_history,
                n_fit=len(train), test_septic=source["test_septic"],
                shares=shares, e16=e16, e21b=e21b, e25=e25,
                torch=torch, device=device,
            ) if not is_control else None
            if condition == "strong_same_assay" and not is_control:
                target_metrics_prepared = prepared
            else:
                target_metrics_prepared = prepared
            _append_eval(
                path=runs_path, rows=rows, done=done, condition=condition,
                part=1, arm=arm, seed=seed, evaluation="B_test", model=model,
                prepared=target_metrics_prepared, indices=test, w=1.0,
                history=history, n_fit=len(train),
                test_septic=source["test_septic"], shares=shares,
                e16=e16, e21b=e21b, e25=e25, torch=torch, device=device,
            )

    # routine-to-selective needs its own routine source model
    result_root = ROOT / "results" / "E29" / ("smoke" if smoke else "")
    prime_models: dict[int, tuple[Any, dict[str, Any]]] = {}
    for seed in seeds:
        path = result_root / "routine_to_selective" / f"seed{seed}" / "gru_A_prime.pt"
        model, history, _ = _ensure_model(
            model_name="gru_A_prime", path=path, preferred_path=None,
            prepared=routine_a_prepared, tensors=routine_tensors,
            train_indices=train, validation_indices=validation, seed=seed,
            max_epochs=max_epochs, device=device, torch=torch,
            functional=functional, e16=e16, e21b=e21b, e25=e25,
            gru_baseline=gru_baseline,
            fit_tally=fit_tally, tally_key="part1",
        )
        prime_models[seed] = (model, history)
        selective_prepared, _ = _prepare_data(original_a, names, routine_scaler, e16)
        _append_eval(
            path=runs_path, rows=rows, done=done, condition="routine_to_selective",
            part=1, arm="gru_A_prime", seed=seed, evaluation="A_test",
            model=model, prepared=routine_a_prepared, indices=test, w=1.0,
            history=history, n_fit=len(train), test_septic=source["test_septic"],
            shares=routine_shares, e16=e16, e21b=e21b, e25=e25,
            torch=torch, device=device,
        )
        _append_eval(
            path=runs_path, rows=rows, done=done, condition="routine_to_selective",
            part=1, arm="gru_A_prime", seed=seed, evaluation="B_test",
            model=model, prepared=selective_prepared, indices=test, w=1.0,
            history=history, n_fit=len(train), test_septic=source["test_septic"],
            shares=share_by_condition["routine_to_selective"], e16=e16,
            e21b=e21b, e25=e25, torch=torch, device=device,
        )
        # reuse the E26s strong-A row if it exists, otherwise fit it
        if not e26._has_row(
            done, "routine_to_selective", 1, "gru_B", "", 0, seed, "B_test",
        ):
            baseline_gru, baseline_history = _ensure_b_control(
                "routine_to_selective", source["a_prepared"], source["tensors"],
                train, validation, seed, smoke=smoke, max_epochs=max_epochs,
                device=device, torch=torch, functional=functional, e16=e16,
                e21b=e21b, e25=e25,
                gru_baseline=gru_baseline, fit_tally=fit_tally,
                tally_key="part1",
            )
            _append_eval(
                path=runs_path, rows=rows, done=done,
                condition="routine_to_selective", part=1, arm="gru_B",
                seed=seed, evaluation="B_test", model=baseline_gru,
                prepared=source["a_prepared"], indices=test, w=1.0,
                history=baseline_history, n_fit=len(train),
                test_septic=source["test_septic"],
                shares=share_by_condition["routine_to_selective"],
                e16=e16, e21b=e21b, e25=e25, torch=torch, device=device,
            )

    return {
        "rate_matching_factor_a": float(factor),
        "rate_matching_target_count": int(target_count),
        "rate_matching_denominator": int(denominator),
        "condition_shares": share_by_condition,
        "routine_source_share": routine_shares,
    }


def _import_e26s_references(
    runs_path: Path, rows: list[dict[str, Any]], done: set[tuple[str, ...]],
    *, smoke: bool,
) -> dict[str, int]:
    source = PILOT / "analysis" / ("e26s_smoke_runs.csv" if smoke else "e26s_runs.csv")
    counters = {"part1": 0, "part2": 0}
    for row in _read_csv(source):
        condition, part, arm, evaluation = (
            row.get("condition"), row.get("part"), row.get("arm"), row.get("eval"),
        )
        keep = (
            condition == "strong_flipped" and part == "1"
            and arm in ("gru_A", "gru_B") and evaluation in ("A_test", "B_test")
        ) or (
            condition == "strong_flipped" and part == "2"
            and arm in ("ft_testing_k", "ft_values_k")
        ) or (
            condition == "strong_same" and part == "1"
            and arm == "gru_B" and evaluation == "B_test"
        )
        if keep:
            imported = {name: row.get(name, "") for name in RUN_COLUMNS}
            if condition == "strong_same":
                imported["condition"] = "routine_to_selective"
            _append(runs_path, rows, done, imported)
            counters["part1" if part == "1" else "part2"] += 1
    print(
        f"E26s result rows imported from {source.relative_to(ROOT)}: "
        f"part1={counters['part1']} part2={counters['part2']}", flush=True,
    )
    return counters


def _layout_columns(n_variables: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(E29_POLICY_SEED + int(seed))
    return np.sort(rng.choice(3 * n_variables, size=2 * n_variables, replace=False))


def _print_layouts(n_variables: int, seeds: tuple[int, ...]) -> dict[int, np.ndarray]:
    value_end = n_variables
    mask_end = 2 * n_variables
    delta_end = 3 * n_variables
    time_index = delta_end
    static_start = time_index + 1
    static_end = static_start + 6
    random_columns = {seed: _layout_columns(n_variables, seed) for seed in seeds}
    layouts = (
        ("ft_testing_k", f"W_m and W_delta columns {value_end}:{delta_end}"),
        ("ft_values_k", f"W_v columns 0:{value_end}"),
        ("ft_mask_k", f"W_m columns {value_end}:{mask_end}"),
        ("ft_delta_k", f"W_delta columns {mask_end}:{delta_end}"),
        ("ft_rand2d_k", "2D sampled columns from the first 3D input columns; per-seed list below"),
        ("ft_full_k", "all model parameters; learning rate LEARNING_RATE/10"),
        ("ft_out_k", "output layer parameters only"),
    )
    print(
        f"E29 gradient-mask input layout (D={n_variables}): values=0:{value_end}, "
        f"mask={value_end}:{mask_end}, delta={mask_end}:{delta_end}, "
        f"time={time_index}, static={static_start}:{static_end}.", flush=True,
    )
    for arm, layout in layouts:
        print(f"Gradient-mask layout {arm}: {layout}.", flush=True)
    for seed, columns in random_columns.items():
        print(f"Gradient-mask layout ft_rand2d_k seed={seed}: {columns.tolist()}.", flush=True)
    print(
        f"New masked arms use the ft_testing_k learning rate "
        "(e25.LEARNING_RATE) and assert every frozen parameter/input column is unchanged.",
        flush=True,
    )
    return random_columns


def _fit_custom_mask(
    source_model: Any, tensors: dict[str, Any], fit_indices: np.ndarray,
    validation_indices: np.ndarray, *, arm: str, allowed_columns: np.ndarray,
    seed: int, e18: Any, e21: Any, torch: Any, functional: Any,
    device: Any, max_epochs: int,
) -> tuple[Any, int, float, int]:
    """E29-only masked fine-tuner for W_m, W_delta, and random 2D columns."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = copy.deepcopy(source_model).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    input_weight = model.gru.weight_ih_l0
    if len(allowed_columns) != input_weight.shape[1]:
        raise ValueError("E29 gradient mask does not match GRU input width")
    allowed = torch.as_tensor(allowed_columns, dtype=torch.bool, device=device)
    input_weight.requires_grad_(True)
    snapshot = input_weight.detach().clone()
    hook = input_weight.register_hook(
        lambda gradient, columns=allowed: gradient * columns.unsqueeze(0)
    )
    frozen_ids = {id(input_weight)}
    frozen_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if id(parameter) not in frozen_ids
    }
    optimizer = torch.optim.Adam([input_weight], lr=e18.LEARNING_RATE)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    total_seconds = 0.0
    started = time.perf_counter()
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        order = torch.randperm(len(fit_indices)).cpu().numpy()
        shuffled = fit_indices[order]
        for start in range(0, len(shuffled), e18.BATCH_SIZE):
            batch = e21._batch_from(
                tensors, shuffled[start:start + e18.BATCH_SIZE], device, torch,
            )
            logits = e21._model_logits(model, "gru", batch, w=1.0)
            if "label_mask" in batch:
                target_mask = batch["label_mask"].bool()
            else:
                target_mask = (
                    torch.arange(logits.shape[1], device=logits.device).unsqueeze(0)
                    < batch["length"].unsqueeze(1)
                )
            loss = functional.binary_cross_entropy_with_logits(
                logits[target_mask], batch["label"][target_mask],
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([input_weight], max_norm=1.0)
            optimizer.step()
        validation_loss = e21._validation_loss(
            model, "gru", tensors, validation_indices, e18.BATCH_SIZE,
            device, torch, functional,
        )
        total_seconds += time.perf_counter() - epoch_started
        if validation_loss < best_loss - 1e-8:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= e18.PATIENCE:
            break
    hook.remove()
    if best_state is not None:
        model.load_state_dict(best_state)
    for name, parameter in model.named_parameters():
        if name in frozen_before and not torch.equal(parameter.detach(), frozen_before[name]):
            raise AssertionError(f"Frozen fine-tuning parameter changed: {name}")
    if not torch.equal(model.gru.weight_ih_l0.detach()[:, ~allowed], snapshot[:, ~allowed]):
        raise AssertionError(f"{arm} changed a frozen GRU input column")
    elapsed = time.perf_counter() - started
    return model, int(epoch), float(total_seconds or elapsed), len(fit_indices)


def _fit_arm(
    arm: str, source_model: Any, tensors: dict[str, Any], fit_indices: np.ndarray,
    validation_indices: np.ndarray, *, seed: int, random_columns: dict[int, np.ndarray],
    n_variables: int, max_epochs: int, device: Any, torch: Any, functional: Any,
    e21b: Any, e23_module: Any, e25: Any,
) -> tuple[Any, int, float, int]:
    e18 = SimpleNamespace(
        BATCH_SIZE=e25.BATCH_SIZE, PATIENCE=e25.PATIENCE,
        LEARNING_RATE=e25.LEARNING_RATE,
    )
    if arm in ("ft_testing_k", "ft_values_k", "ft_full_k", "ft_out_k"):
        model, epochs, seconds, fitted = e23_module._fit_initialized_gru(
            source_model, tensors, fit_indices, validation_indices, arm=arm,
            seed=seed, e18=e18, e21=e21b, torch=torch,
            functional=functional, device=device, max_epochs=max_epochs,
        )
        return model, int(epochs), float(seconds), int(fitted)
    if arm == "ft_mask_k":
        allowed = np.zeros(3 * n_variables + 1 + 6, dtype=bool)
        allowed[n_variables:2 * n_variables] = True
    elif arm == "ft_delta_k":
        allowed = np.zeros(3 * n_variables + 1 + 6, dtype=bool)
        allowed[2 * n_variables:3 * n_variables] = True
    elif arm == "ft_rand2d_k":
        allowed = np.zeros(3 * n_variables + 1 + 6, dtype=bool)
        allowed[random_columns[seed]] = True
    else:
        raise ValueError(f"Unsupported E29 arm {arm!r}")
    return _fit_custom_mask(
        source_model, tensors, fit_indices, validation_indices, arm=arm,
        allowed_columns=allowed, seed=seed, e18=e18, e21=e21b,
        torch=torch, functional=functional, device=device, max_epochs=max_epochs,
    )


def _ensure_e26_part2_refs(
    *, raw: dict[str, np.ndarray], source: dict[str, Any], names: list[str],
    runs_path: Path, rows: list[dict[str, Any]], done: set[tuple[str, ...]],
    seeds: tuple[int, ...], smoke: bool, max_epochs: int, device: Any,
    torch: Any, functional: Any, e16: Any, e21b: Any, e25: Any,
    gru_baseline: Any, fit_tally: dict[str, int],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    a_share = source["a_share"]
    flipped = e26._policy_data(raw, names, "strong", "flipped", a_share)
    prepared, _ = _prepare_data(flipped, names, source["scaler"], e16)
    shares = _condition_shares(raw, flipped, names)
    _print_share("strong_flipped", "E26s original flipped", shares)
    tensors = e21b._as_tensors(prepared, device, torch)
    train, validation, test = source["train"], source["validation"], source["test"]
    patient_y = e25._patient_septic(prepared["label"], prepared["length"])
    test_septic = int(patient_y[test].sum())
    for seed in seeds:
        model, history = source["models"][seed]["gru_A"]
        for evaluation, eval_prepared, eval_shares in (
            ("A_test", source["a_prepared"], shares), ("B_test", prepared, shares),
        ):
            _append_eval(
                path=runs_path, rows=rows, done=done, condition="strong_flipped",
                part=1, arm="gru_A", seed=seed, evaluation=evaluation,
                model=model, prepared=eval_prepared, indices=test, w=1.0,
                history=history, n_fit=len(train), test_septic=test_septic,
                shares=eval_shares, e16=e16, e21b=e21b, e25=e25,
                torch=torch, device=device,
            )
        if not e26._has_row(done, "strong_flipped", 1, "gru_B", "", 0, seed, "B_test"):
            b_model, b_history = _ensure_b_control(
                "strong_flipped", prepared, tensors, train, validation, seed,
                smoke=smoke, max_epochs=max_epochs, device=device, torch=torch,
                functional=functional, e16=e16, e21b=e21b, e25=e25,
                gru_baseline=gru_baseline,
                fit_tally=fit_tally, tally_key="part2",
            )
            _append_eval(
                path=runs_path, rows=rows, done=done,
                condition="strong_flipped", part=1, arm="gru_B", seed=seed,
                evaluation="B_test", model=b_model, prepared=prepared,
                indices=test, w=1.0, history=b_history, n_fit=len(train),
                test_septic=test_septic, shares=shares, e16=e16, e21b=e21b,
                e25=e25, torch=torch, device=device,
            )
    return {"prepared": prepared, "tensors": tensors}, shares


def _run_part2(
    *, raw: dict[str, np.ndarray], names: list[str], source: dict[str, Any],
    runs_path: Path, rows: list[dict[str, Any]], done: set[tuple[str, ...]],
    smoke: bool, max_epochs: int, device: Any, torch: Any, functional: Any,
    e16: Any, e21b: Any, e23_module: Any, e25: Any,
    gru_baseline: Any, fit_tally: dict[str, int], seeds: tuple[int, ...],
    k_values: tuple[int, ...], draws: tuple[int, ...],
    random_columns: dict[int, np.ndarray],
) -> None:
    state, shares = _ensure_e26_part2_refs(
        raw=raw, source=source, names=names, runs_path=runs_path,
        rows=rows, done=done, seeds=seeds, smoke=smoke,
        max_epochs=max_epochs, device=device, torch=torch,
        functional=functional, e16=e16, e21b=e21b, e25=e25,
        gru_baseline=gru_baseline, fit_tally=fit_tally,
    )
    prepared, tensors = state["prepared"], state["tensors"]
    train, validation, test = source["train"], source["validation"], source["test"]
    patient_y = e25._patient_septic(prepared["label"], prepared["length"])
    prevalence = float(np.mean(patient_y[train]))
    test_septic = int(patient_y[test].sum())
    for k in k_values:
        for draw in draws:
            sample_seed = SAMPLE_SEED + 2 * 10000 + 100 * k + draw
            _selected, fit_indices, val_sample = e23_module._draw_subsample(
                patient_y, train, k, prevalence, sample_seed,
            )
            for seed in seeds:
                source_gru = source["models"][seed]["gru_A"][0]
                for arm in PART2_COMPARE_ARMS:
                    if e26._has_row(done, "strong_flipped", 2, arm, k, draw, seed, "B_test"):
                        continue
                    if arm in ("ft_testing_k", "ft_values_k"):
                        # use E26s metrics if present, otherwise refit with the same draw
                        model, epochs, seconds, fitted = _fit_arm(
                            arm, source_gru, tensors, fit_indices, val_sample,
                            seed=seed, random_columns=random_columns,
                            n_variables=e26.MODEL_VARIABLE_COUNT,
                            max_epochs=max_epochs, device=device, torch=torch,
                            functional=functional, e21b=e21b,
                            e23_module=e23_module, e25=e25,
                        )
                    else:
                        model, epochs, seconds, fitted = _fit_arm(
                            arm, source_gru, tensors, fit_indices, val_sample,
                            seed=seed, random_columns=random_columns,
                            n_variables=e26.MODEL_VARIABLE_COUNT,
                            max_epochs=max_epochs, device=device, torch=torch,
                            functional=functional, e21b=e21b,
                            e23_module=e23_module, e25=e25,
                        )
                    fit_tally["part2"] += 1
                    _append_finetune(
                        path=runs_path, rows=rows, done=done,
                        condition="strong_flipped", part=2, arm=arm,
                        k=k, draw=draw, seed=seed, model=model,
                        prepared=prepared, test_indices=test, n_fit=fitted,
                        test_septic=test_septic, epochs=epochs, seconds=seconds,
                        shares=shares, e16=e16, e21b=e21b, e25=e25,
                        torch=torch, device=device,
                    )
                    print(
                        f"fit condition=strong_flipped part=2 arm={arm} k={k} "
                        f"draw={draw} seed={seed} epochs={epochs} seconds={seconds:.1f}",
                        flush=True,
                    )


def _run_part3(
    *, raw: dict[str, np.ndarray], names: list[str], source: dict[str, Any],
    runs_path: Path, rows: list[dict[str, Any]], done: set[tuple[str, ...]],
    smoke: bool, max_epochs: int, device: Any, torch: Any, functional: Any,
    e16: Any, e21b: Any, e23_module: Any, e25: Any,
    gru_baseline: Any, fit_tally: dict[str, int], seeds: tuple[int, ...],
    k_values: tuple[int, ...], draws: tuple[int, ...],
    random_columns: dict[int, np.ndarray],
) -> None:
    base_data = e26._policy_data(raw, names, "strong", "A", source["a_share"])
    shifted_data = _shift_assay_values(base_data, names, source["scaler"])
    prepared, _ = _prepare_data(shifted_data, names, source["scaler"], e16)
    shares = _condition_shares(raw, base_data, names)
    _print_share("strong_same_assay", "strong policy with +1 A-SD assay shift", shares)
    tensors = e21b._as_tensors(prepared, device, torch)
    train, validation, test = source["train"], source["validation"], source["test"]
    patient_y = e25._patient_septic(prepared["label"], prepared["length"])
    prevalence = float(np.mean(patient_y[train]))
    test_septic = int(patient_y[test].sum())
    for seed in seeds:
        source_gru, source_history = source["models"][seed]["gru_A"]
        _append_eval(
            path=runs_path, rows=rows, done=done, condition="strong_same_assay",
            part=1, arm="gru_A", seed=seed, evaluation="A_test",
            model=source_gru, prepared=source["a_prepared"], indices=test,
            w=1.0, history=source_history, n_fit=len(train),
            test_septic=test_septic, shares=shares, e16=e16, e21b=e21b,
            e25=e25, torch=torch, device=device,
        )
        _append_eval(
            path=runs_path, rows=rows, done=done, condition="strong_same_assay",
            part=1, arm="gru_A", seed=seed, evaluation="B_test",
            model=source_gru, prepared=prepared, indices=test, w=1.0,
            history=source_history, n_fit=len(train), test_septic=test_septic,
            shares=shares, e16=e16, e21b=e21b, e25=e25,
            torch=torch, device=device,
        )
        b_model, b_history = _ensure_b_control(
            "strong_same_assay", prepared, tensors, train, validation, seed,
            smoke=smoke, max_epochs=max_epochs, device=device, torch=torch,
            functional=functional, e16=e16, e21b=e21b, e25=e25,
            gru_baseline=gru_baseline,
            fit_tally=fit_tally, tally_key="part3",
        )
        _append_eval(
            path=runs_path, rows=rows, done=done, condition="strong_same_assay",
            part=1, arm="gru_B", seed=seed, evaluation="B_test",
            model=b_model, prepared=prepared, indices=test, w=1.0,
            history=b_history, n_fit=len(train), test_septic=test_septic,
            shares=shares, e16=e16, e21b=e21b, e25=e25,
            torch=torch, device=device,
        )
        for k in k_values:
            for draw in draws:
                sample_seed = SAMPLE_SEED + 2 * 10000 + 100 * k + draw
                _selected, fit_indices, val_sample = e23_module._draw_subsample(
                    patient_y, train, k, prevalence, sample_seed,
                )
                for arm in PART3_ARMS:
                    if e26._has_row(done, "strong_same_assay", 3, arm, k, draw, seed, "B_test"):
                        continue
                    model, epochs, seconds, fitted = _fit_arm(
                        arm, source_gru, tensors, fit_indices, val_sample,
                        seed=seed, random_columns=random_columns,
                        n_variables=e26.MODEL_VARIABLE_COUNT,
                        max_epochs=max_epochs, device=device, torch=torch,
                        functional=functional, e21b=e21b,
                        e23_module=e23_module, e25=e25,
                    )
                    fit_tally["part3"] += 1
                    _append_finetune(
                        path=runs_path, rows=rows, done=done,
                        condition="strong_same_assay", part=3, arm=arm,
                        k=k, draw=draw, seed=seed, model=model,
                        prepared=prepared, test_indices=test, n_fit=fitted,
                        test_septic=test_septic, epochs=epochs, seconds=seconds,
                        shares=shares, e16=e16, e21b=e21b, e25=e25,
                        torch=torch, device=device,
                    )
                    print(
                        f"fit condition=strong_same_assay part=3 arm={arm} k={k} "
                        f"draw={draw} seed={seed} epochs={epochs} seconds={seconds:.1f}",
                        flush=True,
                    )


def _float(row: Mapping[str, Any] | None, field: str) -> float | None:
    if row is None:
        return None
    try:
        value = float(row[field])
        return value if np.isfinite(value) else None
    except (KeyError, TypeError, ValueError):
        return None


def _mean(values: list[float | None]) -> float | None:
    usable = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(usable)) if usable else None


def _summarize(
    runs_path: Path, summary_path: Path, *, smoke: bool, part: str,
    seeds: tuple[int, ...], k_values: tuple[int, ...], draws: tuple[int, ...],
    fit_design: dict[str, int], fit_tally: dict[str, int], provenance: dict[str, Any],
    policy_metadata: dict[str, Any], imported_rows: dict[str, int],
) -> dict[str, Any]:
    rows = _read_csv(runs_path)
    index = {
        (e26._canonical(r.get("condition")), e26._canonical(r.get("part")),
         e26._canonical(r.get("arm")), e26._canonical(r.get("k")),
         e26._canonical(r.get("draw")), e26._canonical(r.get("seed")),
         e26._canonical(r.get("eval"))): r
        for r in rows
    }

    def get(condition: str, part_n: int, arm: str, k: int | str,
            draw: int, seed: int, evaluation: str) -> dict[str, str] | None:
        return index.get((condition, str(part_n), arm, e26._canonical(k),
                          str(draw), str(seed), evaluation))

    part1_conditions = (
        ("strong_flipped", "gru_A", "gru_B"),
        ("strong_flipped_ratematched", "gru_A", "gru_B"),
        ("strong_rate_double", "gru_A", "gru_B"),
        ("routine_to_selective", "gru_A_prime", "gru_B"),
        ("strong_same_assay", "gru_A", "gru_B"),
    )
    part1: dict[str, Any] = {}
    for condition, source_arm, control_arm in part1_conditions:
        seed_records = []
        shares_train: list[float | None] = []
        shares_test: list[float | None] = []
        for seed in seeds:
            base = get(condition, 1, source_arm, "", 0, seed, "B_test")
            ceiling = get(condition, 1, control_arm, "", 0, seed, "B_test")
            if base is None or ceiling is None:
                continue
            base_auc, ceiling_auc = _float(base, "AUROC"), _float(ceiling, "AUROC")
            if base_auc is None or ceiling_auc is None:
                continue
            seed_records.append({
                "seed": seed,
                "source_AUROC_on_B": base_auc,
                "gru_B_AUROC_on_B": ceiling_auc,
                "mismatch_loss_AUROC": ceiling_auc - base_auc,
                "source_log_loss_on_B": _float(base, "log loss"),
                "gru_B_log_loss_on_B": _float(ceiling, "log loss"),
                "kept_lab_share_train": _float(base, "kept share train"),
                "kept_lab_share_test": _float(base, "kept share test"),
            })
            shares_train.append(_float(base, "kept share train"))
            shares_test.append(_float(base, "kept share test"))
        part1[condition] = {
            "n_seeds": len(seed_records),
            "mean_mismatch_loss_AUROC": _mean(
                [item["mismatch_loss_AUROC"] for item in seed_records]
            ),
            "kept_lab_share": {"train": _mean(shares_train), "test": _mean(shares_test)},
            "per_seed": seed_records,
        }

    def summarize_arms(condition: str, part_n: int, arms: tuple[str, ...],
                       baseline_condition: str) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for k in k_values:
            by_arm: dict[str, Any] = {}
            for arm in arms:
                arm_rows = [
                    get(condition, part_n, arm, k, draw, seed, "B_test")
                    for seed in seeds for draw in draws
                ]
                arm_rows = [row for row in arm_rows if row is not None]
                if not arm_rows:
                    continue
                recovered: list[float | None] = []
                for row in arm_rows:
                    seed = int(row["seed"])
                    base = get(baseline_condition, 1, "gru_A", "", 0, seed, "B_test")
                    ceiling = get(baseline_condition, 1, "gru_B", "", 0, seed, "B_test")
                    auc, base_auc, ceiling_auc = (
                        _float(row, "AUROC"), _float(base, "AUROC"), _float(ceiling, "AUROC"),
                    )
                    if None in (auc, base_auc, ceiling_auc):
                        recovered.append(None)
                    else:
                        gap = float(ceiling_auc) - float(base_auc)
                        recovered.append((float(auc) - float(base_auc)) / gap if abs(gap) > 1e-12 else None)
                by_arm[arm] = {
                    "n_runs": len(arm_rows),
                    "mean_AUROC": _mean([_float(row, "AUROC") for row in arm_rows]),
                    "share_mismatch_recovered": _mean(recovered),
                }
            output[str(k)] = by_arm
        return output

    part2 = summarize_arms("strong_flipped", 2, PART2_COMPARE_ARMS, "strong_flipped")
    part3 = summarize_arms("strong_same_assay", 3, PART3_ARMS, "strong_same_assay")
    relevant_k = [str(k) for k in k_values if k <= 100]
    part2_comparisons: dict[str, Any] = {}
    part2_passes: list[bool] = []
    part2_complete = True
    for k in relevant_k:
        values = part2.get(k, {})
        ft = values.get("ft_testing_k", {}).get("mean_AUROC")
        rand = values.get("ft_rand2d_k", {}).get("mean_AUROC")
        mask = values.get("ft_mask_k", {}).get("mean_AUROC")
        delta = values.get("ft_delta_k", {}).get("mean_AUROC")
        value = values.get("ft_values_k", {}).get("mean_AUROC")
        has_testing_comparison = ft is not None and rand is not None and mask is not None
        has_delta_comparison = delta is not None and value is not None
        passes_testing_vs_2d_controls = (
            bool(ft > rand and ft > mask) if has_testing_comparison else None
        )
        passes_delta_vs_values = bool(delta > value) if has_delta_comparison else None
        if passes_testing_vs_2d_controls is None or passes_delta_vs_values is None:
            part2_complete = False
        part2_passes.append(bool(passes_testing_vs_2d_controls) or bool(passes_delta_vs_values))
        part2_comparisons[k] = {
            "ft_testing_beats_ft_rand2d_and_ft_mask": passes_testing_vs_2d_controls,
            "ft_delta_beats_ft_values": passes_delta_vs_values,
        }
    part2_claim = (
        any(part2_passes) if any(part2_passes) else False if part2_complete else None
    )

    ratematched = part1.get("strong_flipped_ratematched", {}).get("mean_mismatch_loss_AUROC")
    routine = part1.get("routine_to_selective", {}).get("mean_mismatch_loss_AUROC")
    assay_mismatch = part1.get("strong_same_assay", {}).get("mean_mismatch_loss_AUROC")
    mismatch_part_a = {
        "strong_flipped_ratematched_at_least_0_01": (
            None if ratematched is None else bool(ratematched >= 0.01)
        ),
        "routine_to_selective_at_least_0_01": (
            None if routine is None else bool(routine >= 0.01)
        ),
        "mean_mismatch_AUROC": {
            "strong_flipped_ratematched": ratematched,
            "strong_rate_double": part1.get("strong_rate_double", {}).get("mean_mismatch_loss_AUROC"),
            "routine_to_selective": routine,
            "strong_same_assay": assay_mismatch,
        },
    }
    assay_informative = None if assay_mismatch is None else bool(assay_mismatch >= 0.01)
    assay_below_threshold = assay_mismatch is not None and assay_mismatch < 0.01
    assay_values_claim = None
    assay_comparisons: dict[str, Any] = {}
    if assay_informative:
        assay_passes: list[bool] = []
        assay_complete = True
        for k in relevant_k:
            values = part3.get(k, {})
            val_auc = values.get("ft_values_k", {}).get("mean_AUROC")
            test_auc = values.get("ft_testing_k", {}).get("mean_AUROC")
            passed = bool(val_auc > test_auc) if val_auc is not None and test_auc is not None else None
            if passed is None:
                assay_complete = False
            else:
                assay_passes.append(passed)
            assay_comparisons[k] = {"ft_values_beats_ft_testing": passed}
        assay_values_claim = (
            any(assay_passes) if any(assay_passes) else False if assay_complete else None
        )

    result: dict[str, Any] = {
        "experiment": "E29 controls for E26s imposed sepsis policies",
        "smoke": bool(smoke), "part_requested": part,
        "seeds": list(seeds), "k_values": list(k_values), "draws": list(draws),
        "run_rows": len(rows), "source_checkpoints": provenance,
        "rate_matching": policy_metadata,
        "imported_E26s_rows": imported_rows,
        "fit_design_counts": fit_design,
        "fit_counts_this_run": fit_tally,
        "part1": part1,
        "part2": {"condition": "strong_flipped", "by_k": part2,
                  "comparisons_at_k_le_100": part2_comparisons,
                  "testing_channel_claim": part2_claim},
        "part3": {"condition": "strong_same_assay", "by_k": part3,
                  "assay_shift_mismatch_at_least_0_01": assay_informative,
                  "comparisons_at_k_le_100": assay_comparisons,
                  "values_ahead_of_testing_claim": assay_values_claim,
                  "interpretation": "uninformative: assay mismatch below 0.01 AUROC"
                  if assay_below_threshold else "pending assay mismatch" if assay_informative is None
                  else "evaluated against ft_testing_k"},
        "SPEC_E29_decision": {
            "part1_rate_and_direction_controls": mismatch_part_a,
            "part2_testing_channel_controls_pass": part2_claim,
            "part3_non_testing_shift_dissociation": assay_values_claim,
            "overall_parameter_source_claim_holds": (
                bool(part2_claim) and bool(assay_values_claim)
                if assay_informative is True and assay_values_claim is not None and part2_claim is not None
                else part2_claim if assay_below_threshold else None
            ),
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return result


def _run(part: str, smoke: bool, threads: int, device_name: str, resume: bool) -> None:
    import torch
    from torch.nn import functional as F

    import data_utils as e16_run
    import train_utils as e21b
    import e25_sepsis_fixes as e25
    from gru_baseline import GRUBaseline

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(int(threads))
    torch.set_num_interop_threads(1)
    raw, names, metadata = e26._load_pooled_data(smoke=smoke)
    seeds, k_values, draws, max_epochs = _active(smoke)
    prefix = "e29_smoke" if smoke else "e29"
    runs_path = PILOT / "analysis" / f"{prefix}_runs.csv"
    summary_path = PILOT / "analysis" / f"{prefix}_summary.json"
    if resume:
        rows, done = e26._load_rows(runs_path)
    else:
        _reset_runs(runs_path)
        rows, done = [], set()
    imported_rows = _import_e26s_references(runs_path, rows, done, smoke=smoke)
    fit_tally = {"source_models": 0, "part1": 0, "part2": 0, "part3": 0}
    source = _source_state(
        raw, names, smoke=smoke, max_epochs=max_epochs, device=device,
        torch=torch, functional=F, e16=e16_run, e21b=e21b, e25=e25,
        gru_baseline=GRUBaseline, fit_tally=fit_tally,
    )
    random_columns = _print_layouts(e26.MODEL_VARIABLE_COUNT, seeds)
    policy_metadata: dict[str, Any] = {
        "a": None, "A_kept_train_count": None, "train_lab_denominator": None,
        "formula": "a=(E26s strong-A kept share * original measured lab cells)/"
                   "(nonworry measured cells + p_lo*worry measured cells); this makes "
                   "the expected flipped-policy B kept count equal to A's realized count.",
        "source_A_share": source["a_share"],
    }

    if part in ("1", "all"):
        policy_metadata.update(_run_part1(
            raw=raw, names=names, source=source, runs_path=runs_path,
            rows=rows, done=done, smoke=smoke, max_epochs=max_epochs,
            device=device, torch=torch, functional=F, e16=e16_run,
            e21b=e21b, e25=e25, gru_baseline=GRUBaseline,
            fit_tally=fit_tally, seeds=seeds,
        ))
        policy_metadata["a"] = policy_metadata.get("rate_matching_factor_a")
        policy_metadata["A_kept_train_count"] = policy_metadata.get("rate_matching_target_count")
        policy_metadata["train_lab_denominator"] = policy_metadata.get("rate_matching_denominator")
    if part in ("2", "all"):
        _run_part2(
            raw=raw, names=names, source=source, runs_path=runs_path,
            rows=rows, done=done, smoke=smoke, max_epochs=max_epochs,
            device=device, torch=torch, functional=F, e16=e16_run,
            e21b=e21b, e23_module=e23, e25=e25,
            gru_baseline=GRUBaseline, fit_tally=fit_tally,
            seeds=seeds, k_values=k_values, draws=draws,
            random_columns=random_columns,
        )
    if part in ("3", "all"):
        _run_part3(
            raw=raw, names=names, source=source, runs_path=runs_path,
            rows=rows, done=done, smoke=smoke, max_epochs=max_epochs,
            device=device, torch=torch, functional=F, e16=e16_run,
            e21b=e21b, e23_module=e23, e25=e25,
            gru_baseline=GRUBaseline, fit_tally=fit_tally,
            seeds=seeds, k_values=k_values, draws=draws,
            random_columns=random_columns,
        )

    design_fits = {
        "part1_E29_policy_controls": 3 * len(seeds),
        "part2_new_parameter_controls": 3 * len(seeds) * len(k_values) * len(draws),
        "part2_existing_E26s_ft_testing_and_values_rows": 2 * len(seeds) * len(k_values) * len(draws),
        "part3_assay_control_ceiling_and_finetunes": (
            len(seeds) + len(PART3_ARMS) * len(seeds) * len(k_values) * len(draws)
        ),
        "source_models_gru_A_if_E26s_checkpoints_missing": len(seeds),
    }
    summary = _summarize(
        runs_path, summary_path, smoke=smoke, part=part, seeds=seeds,
        k_values=k_values, draws=draws, fit_design=design_fits,
        fit_tally=fit_tally, provenance=source["provenance"],
        policy_metadata=policy_metadata, imported_rows=imported_rows,
    )
    print(
        f"E29 complete rows={summary['run_rows']} "
        f"fits_design=part1:{design_fits['part1_E29_policy_controls']} "
        f"part2:{design_fits['part2_new_parameter_controls']} "
        f"part3:{design_fits['part3_assay_control_ceiling_and_finetunes']} "
        f"source_if_missing:{design_fits['source_models_gru_A_if_E26s_checkpoints_missing']} "
        f"fits_this_run={fit_tally} runs={runs_path.relative_to(ROOT)} "
        f"summary={summary_path.relative_to(ROOT)}", flush=True,
    )
    print(f"SPEC E29 decision: {summary['SPEC_E29_decision']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("1", "2", "3", "all"), default="all")
    parser.add_argument("--smoke", action="store_true",
                        help="E26s smoke subset, one seed, k=25, one draw, two epochs")
    parser.add_argument("--threads", type=int, default=4, help="Torch CPU threads")
    parser.add_argument("--device", default="cuda", help="Torch device")
    parser.add_argument("--resume", action="store_true",
                        help="Keep existing E29 rows and skip completed keys")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    _run(args.part, args.smoke, args.threads, args.device, args.resume)


if __name__ == "__main__":
    main()
