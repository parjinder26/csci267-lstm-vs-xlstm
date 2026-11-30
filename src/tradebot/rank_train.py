"""Walk-forward training for the ranking bot: every test day is scored by a model that never saw it.

For each fold: train on everything up to two years before the test block, pick the stopping point
on the following validation years, then score the test block. The last days of train and validation
are dropped because their targets reach forward into the next period.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn

from .panel import TARGET_HORIZON_DAYS, Panel
from .train import build_model, set_seed

RULES = {"momentum_20d": ("ret_20", 1.0), "reversal_5d": ("ret_5", -1.0)}
NEURAL = ("lstm", "transformer")


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    label: str


def make_folds(dates, first_test_year: int, refit_years: int, val_years: int, window: int) -> list[Fold]:
    years = dates.year.to_numpy()
    all_days = np.arange(len(dates))
    folds = []
    y = first_test_year
    while y <= years.max():
        val_start, test_end = y - val_years, y + refit_years - 1
        train = all_days[(years < val_start) & (all_days >= window - 1)]
        val = all_days[(years >= val_start) & (years < y)]
        test = all_days[(years >= y) & (years <= test_end)]
        if len(test) and len(train) > TARGET_HORIZON_DAYS and len(val) > TARGET_HORIZON_DAYS:
            folds.append(Fold(train[:-TARGET_HORIZON_DAYS], val[:-TARGET_HORIZON_DAYS], test, f"{y}-{test_end}"))
        y += refit_years
    return folds


def valid_mask(panel: Panel, window: int) -> np.ndarray:
    """True where a stock has complete features for the whole window ending that day. Past data only."""
    finite = np.isfinite(panel.x).all(axis=2)
    c = np.cumsum(finite, axis=0)
    full = np.zeros_like(finite)
    full[window - 1:] = (c[window - 1:] - np.vstack([np.zeros((1, c.shape[1]), int), c[:-window]])) == window
    return full


def _pool(panel: Panel, days: np.ndarray, valid: np.ndarray, need_target: bool):
    xs, ys, loc = [], [], []
    for t in days:
        m = valid[t] & (np.isfinite(panel.y[t]) if need_target else True)
        names = np.flatnonzero(m)
        xs.append(panel.x[t, names])
        ys.append(panel.y[t, names])
        loc.append(np.stack([np.full(len(names), t), names], axis=1))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(loc)


def _mean_daily_ic(pred: np.ndarray, y: np.ndarray, day: np.ndarray) -> float:
    ics = []
    for t in np.unique(day):
        m = day == t
        if m.sum() >= 5 and np.ptp(pred[m]) > 0:
            ics.append(np.corrcoef(pred[m], y[m])[0, 1])
    return float(np.mean(ics)) if ics else float("-inf")


def _windows(panel: Panel, t: int, names: np.ndarray, window: int) -> torch.Tensor:
    return torch.from_numpy(panel.x[t - window + 1 : t + 1, names].transpose(1, 0, 2).copy())


def _fit_neural(name: str, panel: Panel, fold: Fold, valid: np.ndarray, window: int, cfg: dict, seed: int) -> nn.Module:
    set_seed(seed)
    model = build_model(name, panel.x.shape[2], window, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(seed)
    best_ic, best_state, bad = -np.inf, None, 0
    tr_days = np.array([t for t in fold.train if (valid[t] & np.isfinite(panel.y[t])).sum() >= 5])
    for _ in range(cfg["epochs"]):
        model.train()
        days = rng.permutation(tr_days)[: cfg["days_per_epoch"]]
        for i in range(0, len(days), cfg["batch_days"]):
            xb, yb = [], []
            for t in days[i : i + cfg["batch_days"]]:
                names = np.flatnonzero(valid[t] & np.isfinite(panel.y[t]))
                xb.append(_windows(panel, t, names, window))
                yb.append(torch.from_numpy(panel.y[t, names].astype(np.float32)))
            opt.zero_grad()
            nn.functional.mse_loss(model(torch.cat(xb)), torch.cat(yb)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        ic = _neural_val_ic(model, panel, fold.val, valid, window)
        if ic > best_ic + 1e-5:
            best_ic, bad = ic, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def _neural_val_ic(model, panel, days, valid, window) -> float:
    model.eval()
    ics = []
    with torch.no_grad():
        for t in days:
            names = np.flatnonzero(valid[t] & np.isfinite(panel.y[t]))
            if len(names) < 5:
                continue
            p = model(_windows(panel, t, names, window)).numpy()
            if np.ptp(p) > 0:
                ics.append(np.corrcoef(p, panel.y[t, names])[0, 1])
    return float(np.mean(ics)) if ics else float("-inf")


def score_model(name: str, panel: Panel, folds: list[Fold], window: int, cfg: dict, seed: int) -> np.ndarray:
    """Returns scores [days, stocks], NaN outside the test days or where a stock has no full window."""
    valid = valid_mask(panel, window)
    scores = np.full(panel.ret.shape, np.nan)
    test_days = np.concatenate([f.test for f in folds])

    if name in RULES:
        col, sign = RULES[name]
        c = panel.features.index(col)
        scores[test_days] = sign * panel.x[test_days, :, c]
        return np.where(valid, scores, np.nan)
    if name == "random":
        rng = np.random.default_rng(seed)
        scores[test_days] = rng.standard_normal((len(test_days), panel.ret.shape[1]))
        return np.where(valid, scores, np.nan)

    for fold in folds:
        if name in NEURAL:
            model = _fit_neural(name, panel, fold, valid, window, cfg, seed)
            with torch.no_grad():
                for t in fold.test:
                    names = np.flatnonzero(valid[t])
                    if len(names):
                        scores[t, names] = model(_windows(panel, t, names, window)).numpy()
            continue
        xtr, ytr, _ = _pool(panel, fold.train, valid, True)
        xte, _, loc = _pool(panel, fold.test, valid, False)
        if name == "ridge":
            fit = Ridge(alpha=1.0).fit(xtr, ytr)
            pred = fit.predict(xte)
        elif name == "gbm":
            xva, yva, lva = _pool(panel, fold.val, valid, True)
            fit = HistGradientBoostingRegressor(max_iter=cfg["gbm_trees"], learning_rate=0.05, max_depth=4,
                                                early_stopping=False, random_state=seed).fit(xtr, ytr)
            ic = [_mean_daily_ic(p, yva, lva[:, 0]) for p in fit.staged_predict(xva)]
            best = int(np.argmax(ic))
            for i, p in enumerate(fit.staged_predict(xte)):
                if i == best:
                    pred = p
                    break
        else:
            raise ValueError(f"unknown model: {name}")
        scores[loc[:, 0], loc[:, 1]] = pred
    return scores
