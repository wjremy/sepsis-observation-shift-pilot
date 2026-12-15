"""Tensors, batching, training with early stopping and prediction."""
from __future__ import annotations
import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Mapping
import numpy as np

HIDDEN_DIM = 128


def _as_tensors(
    prepared: dict[str, np.ndarray], device: Any, torch: Any
) -> dict[str, Any]:
    tensors = {
        "x": torch.from_numpy(np.ascontiguousarray(prepared["x"])),
        "m": torch.from_numpy(np.ascontiguousarray(prepared["m"])),
        "label": torch.from_numpy(
            np.ascontiguousarray(prepared["label"].astype(np.float32, copy=False))
        ),
        "length": torch.from_numpy(
            np.ascontiguousarray(prepared["length"].astype(np.int64, copy=False))
        ),
        "static": torch.from_numpy(np.ascontiguousarray(prepared["static"])),
    }
    return {key: value.to(device) for key, value in tensors.items()}


def _batch_from(
    tensors: dict[str, Any], indices: np.ndarray, device: Any, torch: Any
) -> dict[str, Any]:
    ids = torch.as_tensor(indices, dtype=torch.long, device=device)
    return {key: value.index_select(0, ids) for key, value in tensors.items()}


def _valid_mask(lengths: Any, n_steps: int) -> Any:
    torch = __import__("torch")
    return torch.arange(n_steps, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)


def _model_logits(model: Any, kind: str, batch: dict[str, Any], w: Any) -> Any:
    return model(batch["x"], batch["m"], batch["static"], batch["length"])


def _validation_loss(
    model: Any,
    kind: str,
    tensors: dict[str, Any],
    indices: np.ndarray,
    batch_size: int,
    device: Any,
    torch: Any,
    functional: Any,
) -> float:
    model.eval()
    loss_sum = 0.0
    hour_count = 0
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = _batch_from(tensors, indices[start:start + batch_size], device, torch)
            logits = _model_logits(model, kind, batch, w=1.0)
            valid = _valid_mask(batch["length"], logits.shape[1])
            count = int(valid.sum())
            if count:
                loss = functional.binary_cross_entropy_with_logits(
                    logits[valid], batch["label"][valid], reduction="sum"
                )
                loss_sum += float(loss)
                hour_count += count
    return loss_sum / max(hour_count, 1)


def _train_model(
    kind: str,
    *,
    seed: int,
    n_variables: int,
    n_static: int,
    max_hours: int,
    tensors: dict[str, Any],
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    batch_size: int,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    device: Any,
    torch: Any,
    functional: Any,
    GRUBaseline: Any,
) -> tuple[Any, dict[str, Any], float]:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if kind in ("gru", "no_testing_gru"):
        model = GRUBaseline(
            n_variables=n_variables, n_static=n_static, hidden_dim=HIDDEN_DIM,
            max_hours=max_hours, no_testing=(kind == "no_testing_gru"),
        ).to(device)
    else:
        raise ValueError(f"Unknown model kind {kind!r}")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    history: dict[str, Any] = {"train_loss": [], "val_loss": [], "seconds_per_epoch": []}
    total_seconds = 0.0

    for epoch in range(1, max_epochs + 1):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(train_indices)).cpu().numpy()
        shuffled = train_indices[order]
        loss_sum = 0.0
        hour_count = 0
        for start in range(0, len(shuffled), batch_size):
            batch_indices = shuffled[start:start + batch_size]
            batch = _batch_from(tensors, batch_indices, device, torch)
            logits = _model_logits(model, kind, batch, w=1.0)
            valid = _valid_mask(batch["length"], logits.shape[1])
            loss = functional.binary_cross_entropy_with_logits(
                logits[valid], batch["label"][valid]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            count = int(valid.sum())
            loss_sum += float(loss.detach()) * count
            hour_count += count

        train_loss = loss_sum / max(hour_count, 1)
        val_loss = _validation_loss(
            model, kind, tensors, validation_indices, batch_size, device, torch, functional
        )
        seconds = time.perf_counter() - started
        total_seconds += seconds
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["seconds_per_epoch"].append(float(seconds))
        print(
            f"fit {kind} seed={seed} epoch={epoch} train_bce={train_loss:.6f} "
            f"val_bce={val_loss:.6f} seconds={seconds:.1f}", flush=True,
        )
        if val_loss < best_loss - 1e-8:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = int(best_epoch)
    history["epochs_run"] = len(history["train_loss"])
    history["best_val_loss"] = float(best_loss)
    return model, history, total_seconds


def _evaluation_tensors(
    prepared: dict[str, np.ndarray], indices: np.ndarray, device: Any, torch: Any
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    subset = {
        name: values[indices]
        for name, values in prepared.items()
        if name in {"x", "m", "label", "length", "static"}
    }
    tensors = _as_tensors(subset, device, torch)
    labels = np.asarray(prepared["label"][indices], dtype=np.int8)
    lengths = np.asarray(prepared["length"][indices], dtype=np.int64)
    return tensors, labels, lengths


def _predict(
    model: Any,
    kind: str,
    tensors: dict[str, Any],
    *,
    w: float,
    batch_size: int,
    device: Any,
    torch: Any,
) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    indices = np.arange(len(tensors["length"]), dtype=np.int64)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = _batch_from(tensors, indices[start:start + batch_size], device, torch)
            logits = _model_logits(model, kind, batch, w=w)
            predictions.append(torch.sigmoid(logits).detach().cpu().numpy())
    if not predictions:
        return np.empty((0, 0), dtype=np.float64)
    return np.concatenate(predictions, axis=0).astype(np.float64, copy=False)
