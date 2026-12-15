"""E30: fine-tuning the whole GRU input layer (weight_ih_l0 and bias_ih_l0).

Runs on the E26s flipped settings and the E25 hospital pair, reusing their source
models and subsample draws.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

import e26_sepsis_imposed as e26
import finetune_utils as e23

PILOT = Path(__file__).resolve().parent  # pilot/: analysis outputs
ROOT = PILOT.parent  # repo root: data/ and results/ (model checkpoints)
ARMS = (("ft_firstlayer_k", 1.0), ("ft_firstlayer_lr10_k", 0.1))
K_VALUES = (25, 50, 100, 200)
DRAWS = (1, 2, 3)
E26_SEEDS = (26101, 26102)
E25_SEEDS = (25101, 25102)
COLUMNS = ("setting", "arm", "k", "draw", "seed", "AUROC", "AUPRC", "n fit patients",
           "epochs", "seconds")


def _load_done(path: Path) -> set[tuple[str, str, int, int, int]]:
    if not path.is_file():
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        return {(r["setting"], r["arm"], int(r["k"]), int(r["draw"]), int(r["seed"]))
                for r in csv.DictReader(handle)}


def _append(path: Path, row: dict[str, Any]) -> None:
    new = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({c: row[c] for c in COLUMNS})


def _fit_first_layer(source_model, tensors, fit_indices, validation_indices, *, seed, lr,
                     max_epochs, e25, e21b, torch, functional, device):
    """Adam on gru.weight_ih_l0 and gru.bias_ih_l0 only; early stopping as E25."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = copy.deepcopy(source_model).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trained = [model.gru.weight_ih_l0, model.gru.bias_ih_l0]
    for parameter in trained:
        parameter.requires_grad_(True)
    trained_ids = {id(p) for p in trained}
    frozen_before = {name: p.detach().clone() for name, p in model.named_parameters()
                     if id(p) not in trained_ids}
    optimizer = torch.optim.Adam(trained, lr=lr)
    best_loss, best_state, stale, epoch = float("inf"), None, 0, 0
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(fit_indices)).cpu().numpy()
        shuffled = fit_indices[order]
        for start in range(0, len(shuffled), e25.BATCH_SIZE):
            batch = e21b._batch_from(tensors, shuffled[start:start + e25.BATCH_SIZE], device, torch)
            logits = e21b._model_logits(model, "gru", batch, w=1.0)
            if "label_mask" in batch:
                target_mask = batch["label_mask"].bool()
            else:
                target_mask = (torch.arange(logits.shape[1], device=logits.device).unsqueeze(0)
                               < batch["length"].unsqueeze(1))
            loss = functional.binary_cross_entropy_with_logits(
                logits[target_mask], batch["label"][target_mask])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, max_norm=1.0)
            optimizer.step()
        validation_loss = e21b._validation_loss(model, "gru", tensors, validation_indices,
                                                e25.BATCH_SIZE, device, torch, functional)
        if validation_loss < best_loss - 1e-8:
            best_loss, best_state, stale = validation_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= e25.PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    for name, parameter in model.named_parameters():
        if name in frozen_before and not torch.equal(parameter.detach(), frozen_before[name]):
            raise AssertionError(f"first-layer fine-tuning changed frozen parameter {name}")
    return model, int(epoch), float(time.perf_counter() - started)


def _run_arms(setting, source_by_seed, prepared, tensors, test_indices, draws_by_k, *, seeds,
              k_values, draws, done, runs_path, max_epochs, ctx):
    e25, e21b, e16, torch, functional, device = (ctx[k] for k in
                                                 ("e25", "e21b", "e16", "torch", "F", "device"))
    for k in k_values:
        for draw in draws:
            fit_indices, validation_indices = draws_by_k(k, draw)
            for seed in seeds:
                for arm, factor in ARMS:
                    if (setting, arm, k, draw, seed) in done:
                        continue
                    model, epochs, seconds = _fit_first_layer(
                        source_by_seed[seed], tensors, fit_indices, validation_indices,
                        seed=seed, lr=e25.LEARNING_RATE * factor, max_epochs=max_epochs,
                        e25=e25, e21b=e21b, torch=torch, functional=functional, device=device)
                    _labels, _lengths, _pred, metrics = e25._evaluate(
                        model, "gru", prepared, test_indices, e16=e16, e21b=e21b,
                        torch=torch, device=device)
                    row = {"setting": setting, "arm": arm, "k": k, "draw": draw, "seed": seed,
                           "AUROC": metrics["AUROC"], "AUPRC": metrics["AUPRC"],
                           "n fit patients": len(fit_indices), "epochs": epochs,
                           "seconds": round(seconds, 2)}
                    _append(runs_path, row)
                    done.add((setting, arm, k, draw, seed))
                    print(f"fit setting={setting} arm={arm} k={k} draw={draw} seed={seed} "
                          f"epochs={epochs} AUROC={metrics['AUROC']:.4f} seconds={seconds:.1f}",
                          flush=True)


def _e26_settings(ctx, *, smoke, seeds, k_values, draws, done, runs_path, max_epochs):
    e16, e21b, e25 = ctx["e16"], ctx["e21b"], ctx["e25"]
    raw, names, _meta = e26._load_pooled_data(smoke=smoke)
    train = np.flatnonzero(raw["split"] == 0)
    validation = np.flatnonzero(raw["split"] == 1)
    test = np.flatnonzero(raw["split"] == 2)
    model_root = ROOT / "results" / "E26s" / ("smoke" if smoke else "") / "models"
    for strength in ("strong", "moderate"):
        setting = f"{strength}_flipped"
        a_share = e26._a_train_share(raw, names, strength)
        a_prepared, scaler, _shares, _model_names = e26._prepare_policy(
            raw, names, strength, "A", a_share, e16)
        b_prepared, _s, _shares_b, _n = e26._prepare_policy(
            raw, names, strength, "flipped", a_share, e16, scaler=scaler)
        tensors = e21b._as_tensors(b_prepared, ctx["device"], ctx["torch"])
        sources = {}
        for seed in seeds:
            path = model_root / strength / f"seed{seed}" / "gru_A.pt"
            if not path.is_file():
                if not smoke:
                    raise FileNotFoundError(f"missing source checkpoint {path}")
                print(f"smoke: no {path}; skipping {setting}", flush=True)
                break
            sources[seed], _history = e25._load_checkpoint(
                path, "gru", ctx["device"], ctx["GRUBaseline"])
            print(f"source {setting} seed={seed}: {path.relative_to(ROOT)}", flush=True)
        if len(sources) != len(seeds):
            continue
        patient_y = e25._patient_septic(b_prepared["label"], b_prepared["length"])
        prevalence = float(np.mean(patient_y[train]))
        strength_index = e26.STRENGTHS.index(strength)

        def draws_by_k(k, draw, patient_y=patient_y, prevalence=prevalence,
                       strength_index=strength_index):
            sample_seed = e26.SAMPLE_SEED + strength_index * 10000 + 100 * k + draw
            _sel, fit, val = e23._draw_subsample(patient_y, train, k, prevalence, sample_seed)
            return fit, val

        n_var = e26.MODEL_VARIABLE_COUNT
        print(f"layout {setting}: input width {sources[seeds[0]].gru.weight_ih_l0.shape[1]} "
              f"(values 0:{n_var}, mask {n_var}:{2*n_var}, delta {2*n_var}:{3*n_var}, rest); "
              f"all columns and bias_ih trained", flush=True)
        _run_arms(setting, sources, b_prepared, tensors, test, draws_by_k, seeds=seeds,
                  k_values=k_values, draws=draws, done=done, runs_path=runs_path,
                  max_epochs=max_epochs, ctx=ctx)


def _e25_settings(ctx, *, smoke, seeds, k_values, draws, done, runs_path, max_epochs):
    e16, e21b, e25 = ctx["e16"], ctx["e21b"], ctx["e25"]
    raw_data = e16._load_cache()
    raw_data = {site: raw_data[site] for site in e25.SITES}
    if smoke:
        raw_data = {site: e25._smoke_subset_supported(raw_data[site], site, e16)
                    for site in e25.SITES}
    model_root = ROOT / "results" / "E25" / ("smoke" if smoke else "") / "models"
    directions = e25._active_directions(False)  # same order as E25 for direction_index
    for direction_index, (source, target) in enumerate(directions):
        setting = e25._direction_name(source, target)
        scaler = e16._fit_scaler(raw_data[source])
        target_prepared = e16._prepare(raw_data[target], scaler)
        tensors = e21b._as_tensors(target_prepared, ctx["device"], ctx["torch"])
        train = np.flatnonzero(raw_data[target]["split"] == 0)
        test = np.flatnonzero(raw_data[target]["split"] == 2)
        patient_y = e25._patient_septic(raw_data[target]["label"], raw_data[target]["length"])
        prevalence = float(np.mean(patient_y[train]))
        sources = {}
        for seed in seeds:
            path = e25._model_path(model_root, source, seed, "gru")
            if not path.is_file():
                if not smoke:
                    raise FileNotFoundError(f"missing source checkpoint {path}")
                print(f"smoke: no {path}; skipping {setting}", flush=True)
                break
            sources[seed], _history = e25._load_checkpoint(
                path, "gru", ctx["device"], ctx["GRUBaseline"])
            print(f"source {setting} seed={seed}: {path.relative_to(ROOT)}", flush=True)
        if len(sources) != len(seeds):
            continue

        def draws_by_k(k, draw, patient_y=patient_y, prevalence=prevalence, train=train,
                       direction_index=direction_index):
            sample_seed = 250000 + 100000 * direction_index + 1000 * k + draw
            _sel, fit, val = e23._draw_subsample(patient_y, train, k, prevalence, sample_seed)
            return fit, val

        _run_arms(setting, sources, target_prepared, tensors, test, draws_by_k, seeds=seeds,
                  k_values=k_values, draws=draws, done=done, runs_path=runs_path,
                  max_epochs=max_epochs, ctx=ctx)


def _summary(runs_path: Path, summary_path: Path) -> None:
    import pandas as pd
    from scipy import stats
    new = pd.read_csv(runs_path)
    old26 = pd.read_csv(PILOT / "analysis/e26s_runs.csv")
    old25 = pd.read_csv(PILOT / "analysis/e25_runs.csv")
    out = {}
    for setting in new.setting.unique():
        if setting.endswith("flipped"):
            ref = old26[(old26.part == 2) & (old26.condition == setting)]
        else:
            ref = old25[(old25.part == 2) & (old25.direction == setting)]
        both = pd.concat([ref[["arm", "k", "draw", "seed", "AUROC"]],
                          new[new.setting == setting][["arm", "k", "draw", "seed", "AUROC"]]])
        res = {"mean_AUROC": both.groupby(["arm", "k"]).AUROC.mean().unstack().round(4)
               .to_dict(orient="index"), "paired_ours_minus_best_firstlayer": {}}
        for k in sorted(new.k.unique()):
            piv = both[both.k == k].pivot_table(index=["seed", "draw"], columns="arm",
                                                values="AUROC")
            fl = max([a for a, _ in ARMS if a in piv], key=lambda a: piv[a].mean())
            d = (piv["ft_testing_k"] - piv[fl]).dropna()
            if len(d) > 1:
                h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                res["paired_ours_minus_best_firstlayer"][int(k)] = {
                    "vs": fl, "diff": float(d.mean()), "lo": float(d.mean() - h),
                    "hi": float(d.mean() + h), "wins": int((d > 0).sum()), "n": int(len(d))}
        out[setting] = res
    summary_path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({s: v["paired_ours_minus_best_firstlayer"] for s, v in out.items()},
                     indent=1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--only", choices=("all", "e26", "e25"), default="all")
    args = parser.parse_args()

    import torch
    from torch.nn import functional as F
    import data_utils as e16_run
    import train_utils as e21b
    import e25_sepsis_fixes as e25
    from gru_baseline import GRUBaseline

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(args.threads)
    ctx = {"e16": e16_run, "e21b": e21b, "e25": e25, "torch": torch, "F": F,
           "device": device, "GRUBaseline": GRUBaseline}
    prefix = "e30_smoke" if args.smoke else "e30"
    runs_path = PILOT / "analysis" / f"{prefix}_runs.csv"
    done = _load_done(runs_path)
    k_values, draws = ((25,), (1,)) if args.smoke else (K_VALUES, DRAWS)
    max_epochs = 2 if args.smoke else e25.MAX_EPOCHS
    if args.only in ("all", "e26"):
        _e26_settings(ctx, smoke=args.smoke, seeds=E26_SEEDS[:1] if args.smoke else E26_SEEDS,
                      k_values=k_values, draws=draws, done=done, runs_path=runs_path,
                      max_epochs=max_epochs)
    if args.only in ("all", "e25"):
        _e25_settings(ctx, smoke=args.smoke, seeds=E25_SEEDS[:1] if args.smoke else E25_SEEDS,
                      k_values=k_values, draws=draws, done=done, runs_path=runs_path,
                      max_epochs=max_epochs)
    if not args.smoke:
        _summary(runs_path, PILOT / "analysis" / f"{prefix}_summary.json")
    print("E30 complete", flush=True)


if __name__ == "__main__":
    main()
