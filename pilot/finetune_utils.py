"""Few-label subsamples and fine-tuning of a source GRU."""
from __future__ import annotations
import argparse
import contextlib
import copy
import csv
import io
import json
import math
import random
import time
from pathlib import Path
from typing import Any
import numpy as np


def _sample_size(k: int, prevalence: float) -> tuple[int, int]:
    if k < 1 or not 0.0 < prevalence < 1.0:
        raise ValueError("k and training prevalence must be positive and non-degenerate")
    n_survivors = int(round(k * (1.0 - prevalence) / prevalence))
    return k + n_survivors, n_survivors


def _draw_subsample(
    y: np.ndarray,
    pool_indices: np.ndarray,
    k: int,
    prevalence: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw a prevalence-matched sample and a stratified 80/20 split."""
    y = np.asarray(y, dtype=np.int8)
    pool_indices = np.asarray(pool_indices, dtype=np.int64)
    pool_y = y[pool_indices]
    positive_pool = pool_indices[pool_y == 1]
    negative_pool = pool_indices[pool_y == 0]
    _n_total, n_survivors = _sample_size(k, prevalence)
    if k > len(positive_pool) or n_survivors > len(negative_pool):
        raise ValueError(
            f"Cannot draw k={k} from pool with {len(positive_pool)} deaths and "
            f"{len(negative_pool)} survivors"
        )

    rng = np.random.default_rng(int(seed))
    chosen_positive = rng.choice(positive_pool, size=k, replace=False)
    chosen_negative = rng.choice(negative_pool, size=n_survivors, replace=False)
    selected = rng.permutation(np.concatenate((chosen_positive, chosen_negative)))

    fit_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    for group in (chosen_positive, chosen_negative):
        shuffled = rng.permutation(group)
        n_fit = int(math.floor(0.8 * len(shuffled)))
        n_fit = min(max(n_fit, 1), len(shuffled) - 1)
        fit_parts.append(shuffled[:n_fit])
        validation_parts.append(shuffled[n_fit:])
    fit_indices = rng.permutation(np.concatenate(fit_parts))
    validation_indices = rng.permutation(np.concatenate(validation_parts))
    if int(y[selected].sum()) != k:
        raise AssertionError("Subsample does not contain exactly k deaths")
    if len(np.intersect1d(fit_indices, validation_indices)):
        raise AssertionError("Subsample fit and validation records overlap")
    if not np.array_equal(np.sort(np.concatenate((fit_indices, validation_indices))), np.sort(selected)):
        raise AssertionError("Fit/validation split does not cover the sampled records")
    return selected, fit_indices, validation_indices


def _fit_initialized_gru(
    source_model: Any,
    tensors: dict[str, Any],
    fit_indices: np.ndarray,
    validation_indices: np.ndarray,
    *,
    arm: str,
    seed: int,
    e18: Any,
    e21: Any,
    torch: Any,
    functional: Any,
    device: Any,
    max_epochs: int,
) -> tuple[Any, int, float, int]:
    """Fine-tune a copied GRU with the E23 arm's exact trainable parameters."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = copy.deepcopy(source_model).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    hook = None
    input_column_snapshot = None
    allowed_range = None
    if arm in ("ft_full_k", "ft_full_lr1_k"):
        trainable = list(model.parameters())
        for parameter in trainable:
            parameter.requires_grad_(True)
        learning_rate = e18.LEARNING_RATE / 10.0 if arm == "ft_full_k" else e18.LEARNING_RATE
    elif arm in ("ft_testing_k", "ft_values_k"):
        input_weight = model.gru.weight_ih_l0
        input_weight.requires_grad_(True)
        n_variables = model.n_variables
        allowed = torch.zeros(input_weight.shape[1], dtype=torch.bool, device=device)
        # GRUBaseline.forward concatenates [LOCF, mask, delta, time, static].
        # ft_testing_k: mask and delta columns; ft_values_k (control): LOCF value columns.
        allowed_range = (n_variables, 3 * n_variables) if arm == "ft_testing_k" else (0, n_variables)
        allowed[allowed_range[0]:allowed_range[1]] = True
        input_column_snapshot = input_weight.detach().clone()
        hook = input_weight.register_hook(
            lambda gradient, allowed_columns=allowed: gradient * allowed_columns.unsqueeze(0)
        )
        trainable = [input_weight]
        learning_rate = e18.LEARNING_RATE
    elif arm == "ft_out_k":
        trainable = list(model.output.parameters())
        for parameter in trainable:
            parameter.requires_grad_(True)
        learning_rate = e18.LEARNING_RATE
    else:
        raise ValueError(f"Unsupported initialized GRU arm: {arm}")

    trainable_ids = {id(parameter) for parameter in trainable}
    frozen_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if id(parameter) not in trainable_ids
    }
    optimizer = torch.optim.Adam(trainable, lr=learning_rate)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    total_seconds = 0.0
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        order = torch.randperm(len(fit_indices)).cpu().numpy()
        shuffled = fit_indices[order]
        for start in range(0, len(shuffled), e18.BATCH_SIZE):
            batch = e21._batch_from(
                tensors, shuffled[start:start + e18.BATCH_SIZE], device, torch
            )
            logits = e21._model_logits(model, "gru", batch, w=1.0)
            if "label_mask" in batch:
                target_mask = batch["label_mask"].bool()
            else:  # hourly labels (P19): every hour within the stay
                target_mask = (
                    torch.arange(logits.shape[1], device=logits.device).unsqueeze(0)
                    < batch["length"].unsqueeze(1)
                )
            loss = functional.binary_cross_entropy_with_logits(
                logits[target_mask], batch["label"][target_mask]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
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
    if hook is not None:
        hook.remove()
    if best_state is not None:
        model.load_state_dict(best_state)

    for name, parameter in model.named_parameters():
        if name in frozen_before and not torch.equal(parameter.detach(), frozen_before[name]):
            raise AssertionError(f"Frozen fine-tuning parameter changed: {name}")
    if input_column_snapshot is not None:
        allowed_columns = torch.zeros(
            input_column_snapshot.shape[1], dtype=torch.bool, device=device
        )
        allowed_columns[allowed_range[0]:allowed_range[1]] = True
        if not torch.equal(
            model.gru.weight_ih_l0.detach()[:, ~allowed_columns],
            input_column_snapshot[:, ~allowed_columns],
        ):
            raise AssertionError("ft_testing_k changed non-mask/non-delta input columns")
    elapsed = time.perf_counter() - started
    return model, epoch, float(elapsed if total_seconds == 0.0 else total_seconds), len(fit_indices)
