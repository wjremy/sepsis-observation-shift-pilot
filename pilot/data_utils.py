"""Data loading, scaling, model inputs and metrics (AUROC, AUPRC)."""
from __future__ import annotations
import argparse
import copy
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from gru_baseline import GRUBaseline

ROOT = Path(__file__).resolve().parent.parent  # repository root: data/ and results/
CACHE_PATH = ROOT / "data" / "e16_cache.npz"
N_HOURS = 72
BOOTSTRAP_REPS = 200
RUN_SEED = 16016


def _rank_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8).reshape(-1)
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    positives = int(y.sum())
    negatives = y.size - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(y.size, dtype=np.float64)
    start = 0
    while start < y.size:
        stop = start + 1
        while stop < y.size and sorted_score[stop] == sorted_score[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    return float(
        (ranks[y == 1].sum() - positives * (positives + 1) / 2.0)
        / (positives * negatives)
    )


def _average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8).reshape(-1)
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    sorted_score, sorted_y = score[order], y[order]
    tp = fp = 0
    ap = 0.0
    start = 0
    while start < y.size:
        stop = start + 1
        while stop < y.size and sorted_score[stop] == sorted_score[start]:
            stop += 1
        group_tp = int(sorted_y[start:stop].sum())
        group_fp = (stop - start) - group_tp
        tp += group_tp
        fp += group_fp
        ap += (group_tp / positives) * (tp / (tp + fp))
        start = stop
    return float(ap)


def _flatten_patient_hours(
    labels: np.ndarray, scores: np.ndarray, lengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.arange(labels.shape[1])[None, :] < lengths[:, None]
    owner = np.broadcast_to(np.arange(len(lengths))[:, None], valid.shape)[valid]
    return labels[valid].astype(np.int8), scores[valid].astype(np.float64), owner


def _metric_pair(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    return _rank_auc(labels, scores), _average_precision(labels, scores)


def _load_cache() -> dict[str, Any]:
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(f"Missing {CACHE_PATH}; run build_data_cache.py first")
    result: dict[str, Any] = {}
    with np.load(CACHE_PATH, allow_pickle=False) as cache:
        result["variables"] = cache["variables"].astype(str).tolist()
        result["static_variables"] = cache["static_variables"].astype(str).tolist()
        result["split_seed"] = int(cache["split_seed"])
        for hospital in ("A", "B"):
            result[hospital] = {
                key: cache[f"{hospital}_{key}"]
                for key in ("x", "m", "label", "length", "static", "patient_ids", "split")
            }
    return result


def _fit_scaler(source: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    training = source["split"] == 0
    train_x = source["x"][training].astype(np.float64, copy=False)
    train_m = source["m"][training].astype(bool, copy=False)
    n_variables = train_x.shape[2]
    mean = np.zeros(n_variables, dtype=np.float64)
    scale = np.ones(n_variables, dtype=np.float64)
    for j in range(n_variables):
        observed = train_x[:, :, j][train_m[:, :, j]]
        if observed.size:
            mean[j] = observed.mean()
            sd = observed.std()
            scale[j] = sd if np.isfinite(sd) and sd > 0 else 1.0

    train_static = source["static"][training].astype(np.float64, copy=False)
    static_mean = np.zeros(train_static.shape[1], dtype=np.float64)
    static_scale = np.ones(train_static.shape[1], dtype=np.float64)
    for j in range(train_static.shape[1]):
        observed = train_static[:, j][np.isfinite(train_static[:, j])]
        if observed.size:
            static_mean[j] = observed.mean()
            sd = observed.std()
            static_scale[j] = sd if np.isfinite(sd) and sd > 0 else 1.0
    return {"mean": mean, "scale": scale, "static_mean": static_mean,
            "static_scale": static_scale}


def _prepare(hospital_data: dict[str, np.ndarray], scaler: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    raw_x = hospital_data["x"]
    mask = hospital_data["m"].astype(bool, copy=False)
    standardized = (np.where(mask, raw_x, scaler["mean"]) - scaler["mean"]) / scaler["scale"]
    np.clip(standardized, -5.0, 5.0, out=standardized)
    standardized[~mask] = 0.0
    standardized = standardized.astype(np.float32, copy=False)

    raw_static = hospital_data["static"].astype(np.float64, copy=False)
    missing = ~np.isfinite(raw_static)
    filled = np.where(missing, scaler["static_mean"], raw_static)
    static_standardized = (filled - scaler["static_mean"]) / scaler["static_scale"]
    np.clip(static_standardized, -5.0, 5.0, out=static_standardized)
    static_standardized[missing] = 0.0
    static_features = np.concatenate(
        (static_standardized.astype(np.float32), missing.astype(np.float32)), axis=1
    )
    return {
        "x": standardized,
        "m": hospital_data["m"],
        "label": hospital_data["label"],
        "length": hospital_data["length"].astype(np.int64, copy=False),
        "static": static_features,
        "patient_ids": hospital_data["patient_ids"],
        "split": hospital_data["split"],
    }


def _bootstrap_auc_difference(
    labels: np.ndarray,
    deep_scores: np.ndarray,
    gru_scores: np.ndarray,
    lengths: np.ndarray,
    *,
    seed: int,
    n_resamples: int = BOOTSTRAP_REPS,
) -> dict[str, float]:
    """Paired patient bootstrap with tie-aware weighted AUROC per resample."""
    flat_y, flat_deep, owners = _flatten_patient_hours(labels, deep_scores, lengths)
    _, flat_gru, _ = _flatten_patient_hours(labels, gru_scores, lengths)
    deep_auc, gru_auc = _rank_auc(flat_y, flat_deep), _rank_auc(flat_y, flat_gru)

    # sort once, then resample patients as weights
    def grouped_scores(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        order = np.argsort(scores, kind="mergesort")
        ordered = scores[order]
        starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        group_sorted = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(ordered)]))
        group_of_item = np.empty(len(order), dtype=np.int32)
        group_of_item[order] = group_sorted
        return group_of_item, np.diff(np.r_[starts, len(ordered)]), len(starts)

    deep_group, _, n_deep_groups = grouped_scores(flat_deep)
    gru_group, _, n_gru_groups = grouped_scores(flat_gru)
    rng = np.random.default_rng(seed)

    def weighted_auc(groups: np.ndarray, n_groups: int, patient_weights: np.ndarray) -> float:
        weights = patient_weights[owners].astype(np.float64, copy=False)
        positive_by_group = np.bincount(
            groups, weights=weights * (flat_y == 1), minlength=n_groups
        )
        negative_by_group = np.bincount(
            groups, weights=weights * (flat_y == 0), minlength=n_groups
        )
        total_positive = positive_by_group.sum()
        total_negative = negative_by_group.sum()
        if total_positive <= 0 or total_negative <= 0:
            return float("nan")
        negatives_before = np.cumsum(negative_by_group) - negative_by_group
        concordant = np.sum(
            positive_by_group * (negatives_before + 0.5 * negative_by_group)
        )
        return float(concordant / (total_positive * total_negative))

    differences = []
    n_patients = len(lengths)
    for _ in range(n_resamples):
        sampled = rng.integers(0, n_patients, size=n_patients)
        patient_weights = np.bincount(sampled, minlength=n_patients)
        deep_value = weighted_auc(deep_group, n_deep_groups, patient_weights)
        gru_value = weighted_auc(gru_group, n_gru_groups, patient_weights)
        if np.isfinite(deep_value) and np.isfinite(gru_value):
            differences.append(deep_value - gru_value)
    if not differences:
        low = high = float("nan")
    else:
        low, high = np.percentile(differences, [2.5, 97.5]).tolist()
    return {
        "deep_auroc": float(deep_auc),
        "gru_auroc": float(gru_auc),
        "difference": float(deep_auc - gru_auc),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "resamples_used": int(len(differences)),
    }
