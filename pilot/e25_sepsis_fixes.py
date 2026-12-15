"""E25: transfer between the two PhysioNet 2019 hospitals and few-label fine-tuning.

Part 1 evaluates the source GRU (with and without testing inputs) on both hospitals
and trains a GRU on the target. Part 2 fine-tunes the source GRU on k labelled
target patients for each arm in PART2_ARMS. Runs can be resumed.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

import finetune_utils as e23


PILOT = Path(__file__).resolve().parent  # pilot/: analysis outputs
ROOT = PILOT.parent  # repo root: data/ and results/ (model checkpoints)
CACHE_PATH = ROOT / "data" / "e16_cache.npz"
SITES = ("A", "B")
DIRECTIONS = (("A", "B"), ("B", "A"))
SEEDS = (25101, 25102, 25103, 25104, 25105)
PART2_K = (25, 50, 100, 200)
PART2_DRAWS = (1, 2, 3)
SMOKE_MIN_SEPTIC = 30
BATCH_SIZE = 128
MAX_EPOCHS = 30
PATIENCE = 3
LEARNING_RATE = 1e-3
BOOTSTRAP_REPS = 1000
RUN_COLUMNS = (
    "direction", "part", "arm", "k", "draw", "seed", "eval split",
    "AUROC", "AUPRC", "n patients", "n septic patients", "n fit patients",
    "epochs", "seconds",
)
KEY_COLUMNS = ("direction", "part", "arm", "k", "draw", "seed")
PART1_ARMS = (
    "gru_source_test", "gru_target_test",
    "notest_source_test", "notest_target_test", "target_gru_target_test",
)
PART2_ARMS = (
    "ft_full_k", "ft_testing_k", "ft_out_k",
    "ft_full_lr1_k", "ft_values_k",  # controls
)
SOURCE_MODEL_KINDS = ("gru", "no_testing_gru")


def _direction_name(source: str, target: str) -> str:
    return f"{source}_to_{target}"


def _active_directions(smoke: bool) -> tuple[tuple[str, str], ...]:
    return DIRECTIONS[:1] if smoke else DIRECTIONS


def _active_seeds(smoke: bool) -> tuple[int, ...]:
    return SEEDS[:1] if smoke else SEEDS


def _active_part2_seeds(smoke: bool) -> tuple[int, ...]:
    return SEEDS[:1] if smoke else SEEDS[:2]


def _active_k(smoke: bool) -> tuple[int, ...]:
    return (25,) if smoke else PART2_K


def _active_draws(smoke: bool) -> tuple[int, ...]:
    return (1,) if smoke else PART2_DRAWS


def _patient_septic(labels: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    lengths = np.asarray(lengths, dtype=np.int64)
    return np.asarray(
        [bool(np.any(labels[i, : int(lengths[i])] > 0)) for i in range(len(lengths))],
        dtype=np.int8,
    )


def _raw_cache_numpy() -> dict[str, dict[str, np.ndarray]]:
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(f"Missing {CACHE_PATH}; run build_data_cache.py first")
    result: dict[str, dict[str, np.ndarray]] = {}
    with np.load(CACHE_PATH, allow_pickle=False) as cache:
        for site in SITES:
            result[site] = {
                key: cache[f"{site}_{key}"]
                for key in ("x", "m", "label", "length", "static", "patient_ids", "split")
            }
    return result


def _check_subsamples() -> None:
    """Validate the full target-patient sampling design without PyTorch."""
    raw = _raw_cache_numpy()
    for direction_index, (source, target) in enumerate(DIRECTIONS):
        target_data = raw[target]
        train = np.flatnonzero(target_data["split"] == 0)
        septic = _patient_septic(target_data["label"], target_data["length"])
        prevalence = float(np.mean(septic[train]))
        if not 0.0 < prevalence < 1.0:
            raise ValueError(f"{target} training prevalence is degenerate: {prevalence}")
        print(
            f"{source}->{target}: train={len(train)} septic={int(septic[train].sum())} "
            f"prevalence={prevalence:.6f}"
        )
        for k in PART2_K:
            expected_n, expected_nonseptic = e23._sample_size(k, prevalence)
            chosen_draws: list[set[int]] = []
            for draw in PART2_DRAWS:
                sample_seed = 250000 + 100000 * direction_index + 1000 * k + draw
                selected, fit, validation = e23._draw_subsample(
                    septic, train, k, prevalence, sample_seed
                )
                actual_septic = int(septic[selected].sum())
                actual_nonseptic = len(selected) - actual_septic
                if (len(selected), actual_septic, actual_nonseptic) != (
                    expected_n, k, expected_nonseptic
                ):
                    raise AssertionError(
                        f"{source}->{target} k={k} draw={draw}: sample counts mismatch"
                    )
                if len(fit) + len(validation) != len(selected):
                    raise AssertionError("80/20 fit/validation split has incorrect size")
                chosen_draws.append(set(int(i) for i in selected))
                print(
                    f"  k={k} draw={draw} n={len(selected)} septic={actual_septic} "
                    f"nonseptic={actual_nonseptic} prevalence={actual_septic / len(selected):.6f}"
                )
            if any(chosen_draws[i] == chosen_draws[j]
                   for i in range(len(chosen_draws))
                   for j in range(i + 1, len(chosen_draws))):
                raise AssertionError(f"{source}->{target} k={k}: draws are not distinct")
    print("PASS: exact k, nearest target-training prevalence, and distinct draws.")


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


def _row_key(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(_canonical(row.get(name, "")) for name in KEY_COLUMNS)


def _write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _load_rows(path: Path) -> tuple[list[dict[str, str]], set[tuple[str, ...]]]:
    if not path.exists() or path.stat().st_size == 0:
        return [], set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != RUN_COLUMNS:
            raise ValueError(f"Unexpected E25 CSV columns in {path}")
        by_key: dict[tuple[str, ...], dict[str, str]] = {}
        for row in reader:
            by_key[_row_key(row)] = {name: str(row.get(name, "") or "") for name in RUN_COLUMNS}
    rows = list(by_key.values())
    with path.open("r", encoding="utf-8") as handle:
        source_count = max(0, sum(1 for _ in handle) - 1)
    if len(rows) != source_count:
        _write_csv_rows(path, rows)
    return rows, set(by_key)


def _append_row(path: Path, rows: list[dict[str, Any]], done: set[tuple[str, ...]], row: dict[str, Any]) -> None:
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


def _prediction_path(prediction_root: Path, direction: str, part: int, arm: str,
                     k: int | None, draw: int, seed: int) -> Path:
    k_tag = 0 if k is None else int(k)
    return prediction_root / (
        f"preds_{direction}_part{part}_{arm}_k{k_tag}_draw{draw}_seed{seed}.npz"
    )


def _model_path(model_root: Path, site: str, seed: int, kind: str) -> Path:
    return model_root / site / f"seed{seed}" / f"{kind}.pt"


def _save_checkpoint(path: Path, model: Any, kind: str, seed: int,
                     history: dict[str, Any], e16: Any) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "n_variables": int(model.n_variables),
        "n_static": int(model.n_static),
        "hidden_dim": 128,
        "max_hours": int(e16.N_HOURS),
    }
    torch.save({
        "model_kind": kind,
        "model_config": config,
        "state_dict": model.state_dict(),
        "seed": int(seed),
        "history": history,
        "seconds": float(history.get("fit_seconds", 0.0)),
    }, path)


def _load_checkpoint(path: Path, kind: str, device: Any,
                     gru_baseline: Any) -> tuple[Any, dict[str, Any]]:
    import torch

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    config = checkpoint["model_config"]
    if kind not in ("gru", "no_testing_gru"):
        raise ValueError(f"Unknown model kind {kind!r}")
    model = gru_baseline(
        n_variables=config["n_variables"], n_static=config["n_static"],
        hidden_dim=config["hidden_dim"], max_hours=config["max_hours"],
        no_testing=(kind == "no_testing_gru"),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    return model, dict(checkpoint.get("history", {}))


def _fit_fresh(kind: str, seed: int, prepared: dict[str, np.ndarray],
               train_indices: np.ndarray, validation_indices: np.ndarray, *,
               max_epochs: int, device: Any, torch: Any, functional: Any,
               e21b: Any, gru_baseline: Any, e16: Any,
               direction: str) -> tuple[Any, dict[str, Any], float]:
    tensors = e21b._as_tensors(prepared, device, torch)
    with contextlib.redirect_stdout(io.StringIO()):
        model, history, seconds = e21b._train_model(
            kind, seed=int(seed), n_variables=int(tensors["x"].shape[2]),
            n_static=int(tensors["static"].shape[1]), max_hours=e16.N_HOURS,
            tensors=tensors, train_indices=train_indices,
            validation_indices=validation_indices, batch_size=BATCH_SIZE,
            max_epochs=max_epochs, patience=PATIENCE, learning_rate=LEARNING_RATE,
            device=device, torch=torch, functional=functional,
            GRUBaseline=gru_baseline,
        )
    print(
        f"fit direction={direction} model={kind} seed={seed} "
        f"epochs={history['epochs_run']} seconds={seconds:.1f}", flush=True,
    )
    return model, history, float(seconds)


def _ensure_model(site: str, seed: int, kind: str, *, model_root: Path,
                  raw_data: dict[str, dict[str, np.ndarray]],
                  own_prepared: dict[str, dict[str, np.ndarray]], max_epochs: int,
                  device: Any, torch: Any, functional: Any, e16: Any, e21b: Any,
                  gru_baseline: Any, log_direction: str) -> tuple[Any, dict[str, Any]]:
    path = _model_path(model_root, site, seed, kind)
    if path.is_file():
        return _load_checkpoint(path, kind, device, gru_baseline)
    prepared = own_prepared[site]
    model, history, _seconds = _fit_fresh(
        kind, seed, prepared,
        np.flatnonzero(raw_data[site]["split"] == 0),
        np.flatnonzero(raw_data[site]["split"] == 1),
        max_epochs=max_epochs, device=device, torch=torch, functional=functional,
        e21b=e21b, gru_baseline=gru_baseline, e16=e16,
        direction=log_direction,
    )
    history["fit_seconds"] = float(_seconds)
    _save_checkpoint(path, model, kind, seed, history, e16)
    return model, history


def _smoke_subset_supported(raw: dict[str, np.ndarray], site: str,
                            e16: Any) -> dict[str, np.ndarray]:
    """Keep E16's 500-patient split and ensure k=25 is drawable in training."""
    seed_offset = 0 if site == "A" else 1
    rng = np.random.default_rng(e16.RUN_SEED + seed_offset)
    wanted = {0: 350, 1: 75, 2: 75}
    picked: dict[int, np.ndarray] = {}
    for split_id in (0, 1, 2):
        available = np.flatnonzero(raw["split"] == split_id)
        if len(available) < wanted[split_id]:
            raise ValueError(f"Hospital {site} has too few patients in split {split_id}")
        picked[split_id] = rng.permutation(available)[:wanted[split_id]]
    septic = _patient_septic(raw["label"], raw["length"])
    selected_train = picked[0].copy()
    missing = SMOKE_MIN_SEPTIC - int(septic[selected_train].sum())
    if missing > 0:
        candidates = np.flatnonzero((raw["split"] == 0) & (septic == 1))
        candidates = np.setdiff1d(candidates, selected_train, assume_unique=False)
        selected_nonseptic = selected_train[septic[selected_train] == 0]
        if len(candidates) < missing or len(selected_nonseptic) < missing:
            raise ValueError(f"Hospital {site} cannot support the smoke k=25 draw")
        replaced = rng.choice(selected_nonseptic, size=missing, replace=False)
        added = rng.choice(candidates, size=missing, replace=False)
        selected_train[np.isin(selected_train, replaced)] = added
    indices = np.concatenate((selected_train, picked[1], picked[2]))
    return {key: values[indices] for key, values in raw.items()}


def _hourly_metrics(labels: np.ndarray, probabilities: np.ndarray,
                    lengths: np.ndarray, *, e16: Any, e21b: Any,
                    torch: Any, device: Any) -> dict[str, float]:
    length_tensor = torch.as_tensor(lengths, dtype=torch.long, device=device)
    valid = e21b._valid_mask(length_tensor, int(labels.shape[1])).detach().cpu().numpy()
    flat_labels = np.asarray(labels)[valid].astype(np.int8, copy=False)
    flat_probabilities = np.asarray(probabilities)[valid].astype(np.float64, copy=False)
    auroc, auprc = e16._metric_pair(flat_labels, flat_probabilities)
    return {"AUROC": float(auroc), "AUPRC": float(auprc)}


def _evaluate(model: Any, kind: str, prepared: dict[str, np.ndarray],
              indices: np.ndarray, *, e16: Any, e21b: Any,
              torch: Any, device: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    tensors, labels, lengths = e21b._evaluation_tensors(prepared, indices, device, torch)
    predictions = e21b._predict(
        model, kind, tensors, w=1.0, batch_size=BATCH_SIZE, device=device, torch=torch,
    )
    metrics = _hourly_metrics(labels, predictions, lengths, e16=e16, e21b=e21b,
                              torch=torch, device=device)
    return labels, lengths, predictions, metrics


def _save_prediction(path: Path, labels: np.ndarray, lengths: np.ndarray,
                     predictions: np.ndarray, metrics: dict[str, float], *,
                     n_fit: int = 0, epochs: int = 0, seconds: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            label=np.asarray(labels, dtype=np.int8),
            length=np.asarray(lengths, dtype=np.int16),
            prediction=np.asarray(predictions, dtype=np.float32),
            AUROC=np.asarray(metrics["AUROC"], dtype=np.float64),
            AUPRC=np.asarray(metrics["AUPRC"], dtype=np.float64),
            n_fit=np.asarray(n_fit, dtype=np.int32),
            epochs=np.asarray(epochs, dtype=np.int32),
            seconds=np.asarray(seconds, dtype=np.float64),
        )
    os.replace(temporary, path)


def _prediction_metrics(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    with np.load(path, allow_pickle=False) as archive:
        labels = archive["label"]
        lengths = archive["length"].astype(np.int64)
        predictions = archive["prediction"].astype(np.float32)
        metrics = {name: float(archive[name]) for name in ("AUROC", "AUPRC")}
        for name in ("n_fit", "epochs", "seconds"):
            if name in archive.files:
                metrics[name] = float(archive[name])
    return labels, lengths, predictions, metrics


def _upsert_prediction_row(
    *, path: Path, prediction_path: Path, rows: list[dict[str, Any]],
    done: set[tuple[str, ...]], direction: str, part: int, arm: str,
    k: int | None, draw: int, seed: int, eval_split: str,
    n_fit: int, epochs: int, seconds: float, septic_count: int,
    evaluate: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]],
) -> None:
    row_stub = {
        "direction": direction, "part": part, "arm": arm,
        "k": "" if k is None else k, "draw": draw, "seed": seed,
    }
    key = _row_key(row_stub)
    if key in done and prediction_path.is_file():
        return
    if prediction_path.is_file():
        labels, lengths, predictions, metrics = _prediction_metrics(prediction_path)
    else:
        labels, lengths, predictions, metrics = evaluate()
        _save_prediction(
            prediction_path, labels, lengths, predictions, metrics,
            n_fit=n_fit, epochs=epochs, seconds=seconds,
        )
    row = {
        **row_stub,
        "eval split": eval_split,
        "AUROC": metrics["AUROC"], "AUPRC": metrics["AUPRC"],
        "n patients": len(lengths), "n septic patients": int(septic_count),
        "n fit patients": int(n_fit), "epochs": int(epochs),
        "seconds": float(seconds),
    }
    _append_row(path, rows, done, row)


def _part1_evaluate(
    directions: tuple[tuple[str, str], ...], seeds: tuple[int, ...], *,
    raw_data: dict[str, dict[str, np.ndarray]], own_prepared: dict[str, dict[str, np.ndarray]],
    runs_path: Path, prediction_root: Path, model_root: Path,
    rows: list[dict[str, Any]], done: set[tuple[str, ...]],
    device: Any, torch: Any, e16: Any, e21b: Any,
    gru_baseline: Any, max_epochs: int,
) -> None:
    for source, target in directions:
        direction = _direction_name(source, target)
        source_scaler = e16._fit_scaler(raw_data[source])
        source_prepared = e16._prepare(raw_data[source], source_scaler)
        target_prepared = e16._prepare(raw_data[target], source_scaler)
        source_test = np.flatnonzero(raw_data[source]["split"] == 2)
        target_test = np.flatnonzero(raw_data[target]["split"] == 2)
        for seed in seeds:
            source_models: dict[str, tuple[Any, dict[str, Any]]] = {}
            for kind in SOURCE_MODEL_KINDS:
                source_models[kind] = _ensure_model(
                    source, seed, kind, model_root=model_root, raw_data=raw_data,
                    own_prepared=own_prepared, max_epochs=max_epochs,
                    device=device, torch=torch, functional=torch.nn.functional,
                    e16=e16, e21b=e21b,
                    gru_baseline=gru_baseline, log_direction=direction,
                )
            target_model, target_history = _ensure_model(
                target, seed, "gru", model_root=model_root, raw_data=raw_data,
                own_prepared=own_prepared, max_epochs=max_epochs,
                device=device, torch=torch, functional=torch.nn.functional,
                e16=e16, e21b=e21b,
                gru_baseline=gru_baseline, log_direction=direction,
            )
            septic_source = int(_patient_septic(raw_data[source]["label"], raw_data[source]["length"])[source_test].sum())
            septic_target = int(_patient_septic(raw_data[target]["label"], raw_data[target]["length"])[target_test].sum())

            model_rows = (
                ("gru", "gru_source_test", source_prepared, source_test, "source_test"),
                ("gru", "gru_target_test", target_prepared, target_test, "target_test"),
                ("no_testing_gru", "notest_source_test", source_prepared, source_test, "source_test"),
                ("no_testing_gru", "notest_target_test", target_prepared, target_test, "target_test"),
            )
            for kind, arm, prepared, indices, eval_split in model_rows:
                model, history = source_models[kind]
                fit_seconds = float(history.get("fit_seconds", 0.0))
                if not fit_seconds:
                    checkpoint_path = _model_path(model_root, source, seed, kind)
                    fit_seconds = float(_checkpoint_seconds(checkpoint_path, device))
                _upsert_prediction_row(
                    path=runs_path,
                    prediction_path=_prediction_path(prediction_root, direction, 1, arm, None, 0, seed),
                    rows=rows, done=done, direction=direction, part=1, arm=arm,
                    k=None, draw=0, seed=seed, eval_split=eval_split,
                    n_fit=int((raw_data[source]["split"] == 0).sum()),
                    epochs=int(history.get("epochs_run", history.get("epochs", MAX_EPOCHS))),
                    seconds=fit_seconds,
                    septic_count=septic_source if eval_split == "source_test" else septic_target,
                    evaluate=lambda model=model, kind=kind, prepared=prepared, indices=indices: _evaluate(
                        model, kind, prepared, indices, e16=e16,
                        e21b=e21b, torch=torch, device=device,
                    ),
                )

            target_own_prepared = own_prepared[target]
            target_checkpoint = _model_path(model_root, target, seed, "gru")
            target_seconds = _checkpoint_seconds(target_checkpoint, device)
            _upsert_prediction_row(
                path=runs_path,
                prediction_path=_prediction_path(prediction_root, direction, 1, "target_gru_target_test", None, 0, seed),
                rows=rows, done=done, direction=direction, part=1,
                arm="target_gru_target_test", k=None, draw=0, seed=seed,
                eval_split="target_test", n_fit=int((raw_data[target]["split"] == 0).sum()),
                epochs=int(target_history.get("epochs_run", MAX_EPOCHS)),
                seconds=target_seconds, septic_count=septic_target,
                evaluate=lambda: _evaluate(
                    target_model, "gru", target_own_prepared, target_test,
                    e16=e16, e21b=e21b, torch=torch, device=device,
                ),
            )


def _checkpoint_seconds(path: Path, device: Any) -> float:
    import torch

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    return float(checkpoint.get("seconds", 0.0))


def _ensure_part2_references(
    directions: tuple[tuple[str, str], ...], seeds: tuple[int, ...], *,
    raw_data: dict[str, dict[str, np.ndarray]], own_prepared: dict[str, dict[str, np.ndarray]],
    runs_path: Path, prediction_root: Path, model_root: Path,
    rows: list[dict[str, Any]], done: set[tuple[str, ...]],
    device: Any, torch: Any, e16: Any, e21b: Any,
    gru_baseline: Any, max_epochs: int,
) -> None:
    for source, target in directions:
        direction = _direction_name(source, target)
        scaler = e16._fit_scaler(raw_data[source])
        target_prepared = e16._prepare(raw_data[target], scaler)
        target_own_prepared = own_prepared[target]
        target_test = np.flatnonzero(raw_data[target]["split"] == 2)
        septic_target = int(_patient_septic(raw_data[target]["label"], raw_data[target]["length"])[target_test].sum())
        for seed in seeds:
            source_model, source_history = _ensure_model(
                source, seed, "gru", model_root=model_root, raw_data=raw_data,
                own_prepared=own_prepared, max_epochs=max_epochs,
                device=device, torch=torch, functional=torch.nn.functional,
                e16=e16, e21b=e21b,
                gru_baseline=gru_baseline, log_direction=direction,
            )
            target_model, target_history = _ensure_model(
                target, seed, "gru", model_root=model_root, raw_data=raw_data,
                own_prepared=own_prepared, max_epochs=max_epochs,
                device=device, torch=torch, functional=torch.nn.functional,
                e16=e16, e21b=e21b,
                gru_baseline=gru_baseline, log_direction=direction,
            )
            for model, arm, history, fit_site in (
                (source_model, "gru_target_test", source_history, source),
                (target_model, "target_gru_target_test", target_history, target),
            ):
                checkpoint_path = _model_path(model_root, fit_site, seed, "gru")
                _upsert_prediction_row(
                    path=runs_path,
                    prediction_path=_prediction_path(prediction_root, direction, 1, arm, None, 0, seed),
                    rows=rows, done=done, direction=direction, part=1, arm=arm,
                    k=None, draw=0, seed=seed, eval_split="target_test",
                    n_fit=int((raw_data[fit_site]["split"] == 0).sum()),
                    epochs=int(history.get("epochs_run", MAX_EPOCHS)),
                    seconds=_checkpoint_seconds(checkpoint_path, device),
                    septic_count=septic_target,
                    evaluate=lambda model=model, arm=arm: _evaluate(
                        model, "gru", target_own_prepared if arm == "target_gru_target_test" else target_prepared,
                        target_test,
                        e16=e16, e21b=e21b, torch=torch, device=device,
                    ),
                )


def _part2_run(
    directions: tuple[tuple[str, str], ...], seeds: tuple[int, ...],
    k_values: tuple[int, ...], draws: tuple[int, ...], *,
    raw_data: dict[str, dict[str, np.ndarray]], own_prepared: dict[str, dict[str, np.ndarray]],
    runs_path: Path, prediction_root: Path, model_root: Path,
    rows: list[dict[str, Any]], done: set[tuple[str, ...]], smoke: bool,
    device: Any, torch: Any, functional: Any, e16: Any, e21b: Any,
    e23_module: Any, gru_baseline: Any,
) -> None:
    max_epochs = 2 if smoke else MAX_EPOCHS
    e18 = SimpleNamespace(
        N_HOURS=e16.N_HOURS, BATCH_SIZE=BATCH_SIZE,
        PATIENCE=PATIENCE, LEARNING_RATE=LEARNING_RATE,
    )
    for direction_index, (source, target) in enumerate(directions):
        direction = _direction_name(source, target)
        scaler = e16._fit_scaler(raw_data[source])
        target_prepared = e16._prepare(raw_data[target], scaler)
        tensors = e21b._as_tensors(target_prepared, device, torch)
        train_indices = np.flatnonzero(raw_data[target]["split"] == 0)
        target_test = np.flatnonzero(raw_data[target]["split"] == 2)
        patient_y = _patient_septic(raw_data[target]["label"], raw_data[target]["length"])
        prevalence = float(np.mean(patient_y[train_indices]))
        test_septic = int(patient_y[target_test].sum())
        for seed in seeds:
            source_gru, _source_history = _ensure_model(
                source, seed, "gru", model_root=model_root, raw_data=raw_data,
                own_prepared=own_prepared, max_epochs=max_epochs,
                device=device, torch=torch, functional=functional,
                e16=e16, e21b=e21b,
                gru_baseline=gru_baseline, log_direction=direction,
            )
            for k in k_values:
                for draw in draws:
                    sample_seed = 250000 + 100000 * direction_index + 1000 * k + draw
                    selected, fit_indices, validation_indices = e23_module._draw_subsample(
                        patient_y, train_indices, k, prevalence, sample_seed,
                    )
                    for arm in PART2_ARMS:
                        prediction_path = _prediction_path(
                            prediction_root, direction, 2, arm, k, draw, seed,
                        )
                        row_stub = {
                            "direction": direction, "part": 2, "arm": arm,
                            "k": k, "draw": draw, "seed": seed,
                        }
                        key = _row_key(row_stub)
                        if key in done and prediction_path.is_file():
                            continue
                        if prediction_path.is_file():
                            labels, lengths, predictions, metrics = _prediction_metrics(prediction_path)
                            model = None
                            fit_epochs = int(metrics.get("epochs", 0.0))
                            seconds = float(metrics.get("seconds", 0.0))
                            fitted_count = int(metrics.get("n_fit", len(fit_indices)))
                        else:
                            model, fit_epochs, seconds, fitted_count = e23_module._fit_initialized_gru(
                                source_gru, tensors, fit_indices, validation_indices,
                                arm=arm, seed=int(seed), e18=e18, e21=e21b,
                                torch=torch, functional=functional, device=device,
                                max_epochs=max_epochs,
                            )
                            fit_epochs = int(fit_epochs)
                            print(
                                f"fit direction={direction} part=2 arm={arm} k={k} "
                                f"draw={draw} seed={seed} epochs={fit_epochs} "
                                f"seconds={float(seconds):.1f}", flush=True,
                            )
                            labels, lengths, predictions, metrics = _evaluate(
                                model, "gru", target_prepared, target_test,
                                e16=e16, e21b=e21b, torch=torch, device=device,
                            )
                            _save_prediction(
                                prediction_path, labels, lengths, predictions, metrics,
                                n_fit=fitted_count, epochs=fit_epochs, seconds=float(seconds),
                            )
                        row = {
                            **row_stub, "eval split": "target_test",
                            "AUROC": metrics["AUROC"], "AUPRC": metrics["AUPRC"],
                            "n patients": len(lengths), "n septic patients": test_septic,
                            "n fit patients": int(fitted_count),
                            "epochs": int(fit_epochs), "seconds": float(seconds),
                        }
                        _append_row(runs_path, rows, done, row)


def _flatten_valid(labels: np.ndarray, scores: np.ndarray,
                   lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    lengths = np.asarray(lengths, dtype=np.int64)
    valid = np.arange(labels.shape[1])[None, :] < lengths[:, None]
    owners = np.broadcast_to(np.arange(len(lengths))[:, None], valid.shape)[valid]
    return labels[valid].astype(np.int8, copy=False), scores[valid].astype(np.float64, copy=False), owners


def _score_pair(labels: np.ndarray, scores: np.ndarray, lengths: np.ndarray,
                e16: Any) -> dict[str, float]:
    flat_y, flat_p, _owners = _flatten_valid(labels, scores, lengths)
    auroc, auprc = e16._metric_pair(flat_y, flat_p)
    return {"AUROC": float(auroc), "AUPRC": float(auprc)}


def _bootstrap_pair(labels: np.ndarray, left: np.ndarray, right: np.ndarray,
                    lengths: np.ndarray, *, seed: int, e16: Any) -> dict[str, float]:
    return e16._bootstrap_auc_difference(
        labels, left, right, lengths, seed=int(seed), n_resamples=BOOTSTRAP_REPS,
    )


def _read_prediction_stack(prediction_root: Path, direction: str, part: int,
                           arm: str, seeds: tuple[int, ...], *, k: int | None = None,
                           draws: tuple[int, ...] = (0,)) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    predictions: list[np.ndarray] = []
    labels: np.ndarray | None = None
    lengths: np.ndarray | None = None
    for draw in draws:
        for seed in seeds:
            path = _prediction_path(prediction_root, direction, part, arm, k, draw, seed)
            if not path.is_file():
                continue
            current_labels, current_lengths, current_predictions, _metrics = _prediction_metrics(path)
            if labels is None:
                labels, lengths = current_labels, current_lengths
            elif not (np.array_equal(labels, current_labels) and np.array_equal(lengths, current_lengths)):
                raise ValueError(f"Prediction labels differ across fits for {direction}")
            predictions.append(current_predictions)
    if not predictions or labels is None or lengths is None:
        return None
    return labels, lengths, np.mean(np.stack(predictions, axis=0), axis=0)


def _mean(values: list[float]) -> float | None:
    finite = [float(value) for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def _interval(values: list[float]) -> list[float | None]:
    finite = [float(value) for value in values if np.isfinite(value)]
    if not finite:
        return [None, None]
    return [float(value) for value in np.percentile(finite, [2.5, 97.5])]


def _summary(runs_path: Path, summary_path: Path, prediction_root: Path, *,
             smoke: bool, device_name: str, threads: int,
             directions: tuple[tuple[str, str], ...], part2_seeds: tuple[int, ...],
             k_values: tuple[int, ...], draws: tuple[int, ...], e16: Any) -> dict[str, Any]:
    rows, _done = _load_rows(runs_path)
    summary: dict[str, Any] = {
        "experiment": "E25 unadapted transfer and targeted re-learning on the PhysioNet 2019 sepsis hospital pair",
        "smoke": bool(smoke), "device": device_name, "threads": int(threads),
        "directions": [_direction_name(a, b) for a, b in directions],
        "run_rows": len(rows),
        "interval_conventions": {
            "part1": "paired patient bootstrap of target-test patients, 1000 resamples, predictions averaged over seeds",
            "part2": "95% percentile interval across seed/draw run metrics; gap share is matched by seed",
        },
        "part1": {}, "part2": {},
    }
    sources = {source for source, _target in directions}
    targets = {target for _source, target in directions}
    planned_part1_fits = (
        len(SOURCE_MODEL_KINDS) * len(sources) + len(targets - sources)
    ) * len(_active_seeds(smoke))
    planned_part2_fits = len(directions) * len(part2_seeds) * len(k_values) * len(draws) * len(PART2_ARMS)
    summary["design"] = {
        "part1_seeds": sorted({
            int(row["seed"]) for row in rows
            if row["part"] == "1" and row["arm"] in ("gru_target_test", "target_gru_target_test")
        }),
        "part2_seeds": list(part2_seeds), "k": list(k_values), "draws_per_k": len(draws),
        "part1_unique_fits": planned_part1_fits,
        "part2_fits": planned_part2_fits,
        "gradient_mask_input_layout_zero_based_half_open": {
            "LOCF_values": "[0, 34)",
            "measurement_masks": "[34, 68)",
            "time_since_last_measurement": "[68, 102)",
            "hour_fraction": "[102, 103)",
            "static_features": "[103, 109)",
            "ft_testing_trainable_columns": "[34, 102)",
        },
        "smoke": (
            "500 patients per hospital (350/75/75 splits), 2 epochs, one seed, "
            "k=25, one draw, A->B; training subset minimally enriched to 30 septic "
            "patients per hospital so k=25 is drawable"
        ) if smoke else None,
    }
    for source, target in directions:
        direction = _direction_name(source, target)
        direction_rows = [row for row in rows if row["direction"] == direction and row["part"] == "1"]
        reference_seeds = tuple(sorted({
            int(row["seed"]) for row in direction_rows if row["arm"] == "gru_target_test"
        }))
        notest_seeds = tuple(sorted({
            int(row["seed"]) for row in direction_rows if row["arm"] == "notest_target_test"
        }))
        metric_means: dict[str, Any] = {}
        for arm in PART1_ARMS:
            arm_rows = [row for row in direction_rows if row["arm"] == arm]
            metric_means[arm] = {
                "AUROC_mean_over_seeds": _mean([float(row["AUROC"]) for row in arm_rows]),
                "AUPRC_mean_over_seeds": _mean([float(row["AUPRC"]) for row in arm_rows]),
                "n_runs": len(arm_rows),
            }
        group: dict[str, Any] = {"mean_metrics": metric_means}
        target_baseline = _read_prediction_stack(
            prediction_root, direction, 1, "target_gru_target_test", reference_seeds,
        )
        source_gru = _read_prediction_stack(
            prediction_root, direction, 1, "gru_target_test", reference_seeds,
        )
        notest = _read_prediction_stack(
            prediction_root, direction, 1, "notest_target_test", notest_seeds,
        )
        if target_baseline and source_gru:
            labels, lengths, target_p = target_baseline
            source_labels, source_lengths, source_p = source_gru
            if np.array_equal(labels, source_labels) and np.array_equal(lengths, source_lengths):
                target_metrics = _score_pair(labels, target_p, lengths, e16)
                source_metrics = _score_pair(labels, source_p, lengths, e16)
                baseline_boot = _bootstrap_pair(labels, target_p, source_p, lengths,
                                                seed=252500 + (0 if source == "A" else 1000), e16=e16)
                group["target_gru_minus_source_gru"] = {
                    "gap_AUROC": target_metrics["AUROC"] - source_metrics["AUROC"],
                    "patient_bootstrap_ci95": [baseline_boot["ci95_low"], baseline_boot["ci95_high"]],
                    "source_gru_AUROC": source_metrics["AUROC"],
                    "target_gru_AUROC": target_metrics["AUROC"],
                }
                if notest and notest_seeds == reference_seeds:
                    no_labels, no_lengths, no_p = notest
                    boot = _bootstrap_pair(labels, no_p, source_p, lengths,
                                           seed=252700 + (0 if source == "A" else 1000), e16=e16)
                    group["notest_minus_source_gru"] = {
                        "difference": boot["difference"],
                        "patient_bootstrap_ci95": [boot["ci95_low"], boot["ci95_high"]],
                    }
        summary["part1"][direction] = group

        part2_group: dict[str, Any] = {}
        part2_target_baseline = _read_prediction_stack(
            prediction_root, direction, 1, "target_gru_target_test", part2_seeds,
        )
        part2_source_gru = _read_prediction_stack(
            prediction_root, direction, 1, "gru_target_test", part2_seeds,
        )
        source_auc_by_seed = {
            int(row["seed"]): float(row["AUROC"])
            for row in rows if row["direction"] == direction and row["part"] == "1"
            and row["arm"] == "gru_target_test" and row["seed"] in {str(s) for s in part2_seeds}
        }
        target_auc_by_seed = {
            int(row["seed"]): float(row["AUROC"])
            for row in rows if row["direction"] == direction and row["part"] == "1"
            and row["arm"] == "target_gru_target_test" and row["seed"] in {str(s) for s in part2_seeds}
        }
        for k in k_values:
            for arm in PART2_ARMS:
                prediction_group = _read_prediction_stack(
                    prediction_root, direction, 2, arm, part2_seeds, k=k, draws=draws,
                )
                run_rows = [row for row in rows if row["direction"] == direction
                            and row["part"] == "2" and row["arm"] == arm
                            and _canonical(row["k"]) == str(k)]
                if not run_rows and not prediction_group:
                    continue
                record: dict[str, Any] = {
                    "AUROC_mean_over_runs": _mean([float(row["AUROC"]) for row in run_rows]),
                    "AUROC_run_interval95": _interval([float(row["AUROC"]) for row in run_rows]),
                    "AUPRC_mean_over_runs": _mean([float(row["AUPRC"]) for row in run_rows]),
                    "n_runs": len(run_rows),
                }
                paired_gaps: list[float] = []
                paired_gains: list[float] = []
                paired_shares: list[float] = []
                for run_row in run_rows:
                    run_seed = int(run_row["seed"])
                    if run_seed not in source_auc_by_seed or run_seed not in target_auc_by_seed:
                        continue
                    gap_value = target_auc_by_seed[run_seed] - source_auc_by_seed[run_seed]
                    gain_value = float(run_row["AUROC"]) - source_auc_by_seed[run_seed]
                    paired_gaps.append(gap_value)
                    paired_gains.append(gain_value)
                    if abs(gap_value) > 1e-12:
                        paired_shares.append(gain_value / gap_value)
                record["gap_recovery"] = {
                    "target_minus_source_gap_mean": _mean(paired_gaps),
                    "target_minus_source_gap_interval95": _interval(paired_gaps),
                    "gain_vs_source_mean": _mean(paired_gains),
                    "gain_vs_source_interval95": _interval(paired_gains),
                    "share_of_gap_recovered_mean": _mean(paired_shares),
                    "share_of_gap_recovered_interval95": _interval(paired_shares),
                    "n_matched_runs": len(paired_shares),
                }
                if prediction_group:
                    labels, lengths, averaged = prediction_group
                    record["mean_prediction_metrics"] = _score_pair(labels, averaged, lengths, e16)
                    if part2_source_gru and part2_target_baseline:
                        src_labels, src_lengths, src_pred = part2_source_gru
                        tgt_labels, tgt_lengths, tgt_pred = part2_target_baseline
                        if (np.array_equal(labels, src_labels) and np.array_equal(labels, tgt_labels)
                                and np.array_equal(lengths, src_lengths) and np.array_equal(lengths, tgt_lengths)):
                            source_auc = _score_pair(labels, src_pred, lengths, e16)["AUROC"]
                            target_auc = _score_pair(labels, tgt_pred, lengths, e16)["AUROC"]
                            arm_auc = record["mean_prediction_metrics"]["AUROC"]
                            gap = target_auc - source_auc
                            gain = arm_auc - source_auc
                            record["mean_prediction_gap_recovery"] = {
                                "source_gru_AUROC": source_auc,
                                "target_gru_AUROC": target_auc,
                                "arm_AUROC": arm_auc,
                                "target_minus_source_gap": gap,
                                "gain_vs_source": gain,
                                "share_of_gap_recovered": gain / gap if abs(gap) > 1e-12 else None,
                            }
                part2_group[f"k{k}_{arm}"] = record
        summary["part2"][direction] = part2_group

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(summary), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return summary


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _run(device_name: str, threads: int, smoke: bool, part: str) -> tuple[Path, Path]:
    import torch
    from torch.nn import functional as F

    import data_utils as e16_run
    import train_utils as e21b
    from gru_baseline import GRUBaseline

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(int(threads))
    torch.set_num_interop_threads(1)

    directions = _active_directions(smoke)
    seeds = _active_seeds(smoke)
    part2_seeds = _active_part2_seeds(smoke)
    k_values = _active_k(smoke)
    draws = _active_draws(smoke)
    prefix = "e25_smoke" if smoke else "e25"
    runs_path = PILOT / "analysis" / f"{prefix}_runs.csv"
    summary_path = PILOT / "analysis" / f"{prefix}_summary.json"
    output_root = ROOT / "results" / "E25" / ("smoke" if smoke else "")
    model_root = output_root / "models"
    prediction_root = output_root

    raw_data = e16_run._load_cache()
    raw_data = {site: raw_data[site] for site in SITES}
    if smoke:
        raw_data = {
            site: _smoke_subset_supported(raw_data[site], site, e16_run)
            for site in SITES
        }
    own_prepared: dict[str, dict[str, np.ndarray]] = {}
    for site in SITES:
        scaler = e16_run._fit_scaler(raw_data[site])
        own_prepared[site] = e16_run._prepare(raw_data[site], scaler)

    rows, done = _load_rows(runs_path)
    max_epochs = 2 if smoke else MAX_EPOCHS
    if part in ("1", "all"):
        for source, target in directions:
            direction = _direction_name(source, target)
            for seed in seeds:
                for kind in SOURCE_MODEL_KINDS:
                    _ensure_model(
                        source, seed, kind, model_root=model_root, raw_data=raw_data,
                        own_prepared=own_prepared, max_epochs=max_epochs,
                        device=device, torch=torch, functional=F, e16=e16_run,
                        e21b=e21b, gru_baseline=GRUBaseline,
                        log_direction=direction,
                    )
                _ensure_model(
                    target, seed, "gru", model_root=model_root, raw_data=raw_data,
                    own_prepared=own_prepared, max_epochs=max_epochs,
                    device=device, torch=torch, functional=F, e16=e16_run,
                    e21b=e21b, gru_baseline=GRUBaseline,
                    log_direction=direction,
                )
        _part1_evaluate(
            directions, seeds, raw_data=raw_data, own_prepared=own_prepared,
            runs_path=runs_path, prediction_root=prediction_root, model_root=model_root,
            rows=rows, done=done, device=device, torch=torch, e16=e16_run,
            e21b=e21b, gru_baseline=GRUBaseline,
            max_epochs=max_epochs,
        )
    if part in ("2", "all"):
        _ensure_part2_references(
            directions, part2_seeds, raw_data=raw_data, own_prepared=own_prepared,
            runs_path=runs_path, prediction_root=prediction_root, model_root=model_root,
            rows=rows, done=done, device=device, torch=torch, e16=e16_run,
            e21b=e21b, gru_baseline=GRUBaseline,
            max_epochs=max_epochs,
        )
        _part2_run(
            directions, part2_seeds, k_values, draws,
            raw_data=raw_data, own_prepared=own_prepared, runs_path=runs_path,
            prediction_root=prediction_root, model_root=model_root,
            rows=rows, done=done, smoke=smoke, device=device, torch=torch,
            functional=F, e16=e16_run, e21b=e21b, e23_module=e23,
            gru_baseline=GRUBaseline,
        )
    summary = _summary(
        runs_path, summary_path, prediction_root,
        smoke=smoke, device_name=str(device), threads=threads,
        directions=directions, part2_seeds=part2_seeds,
        k_values=k_values, draws=draws, e16=e16_run,
    )
    fit_counts = {
        "part1_design": (
            len(SOURCE_MODEL_KINDS) * len(SITES) * len(seeds) if len(directions) == 2
            else (len(SOURCE_MODEL_KINDS) + 1) * len(seeds)
        ),
        "part2_design": len(directions) * len(part2_seeds) * len(k_values) * len(draws) * len(PART2_ARMS),
    }
    print(
        f"E25 complete rows={summary['run_rows']} fits_design="
        f"part1:{fit_counts['part1_design']} part2:{fit_counts['part2_design']} "
        f"runs={runs_path.relative_to(ROOT)} summary={summary_path.relative_to(ROOT)}",
        flush=True,
    )
    return runs_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    parser.add_argument("--threads", type=int, default=4, help="Torch CPU threads")
    parser.add_argument("--smoke", action="store_true",
                        help="500 patients per hospital, 2 epochs, one seed, k=25, one draw, A->B")
    parser.add_argument("--part", choices=("1", "2", "all"), default="all")
    parser.add_argument("--check", action="store_true",
                        help="Run NumPy-only prevalence-matched subsample checks")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.check:
        _check_subsamples()
        return
    _run(args.device, args.threads, args.smoke, args.part)


if __name__ == "__main__":
    main()
