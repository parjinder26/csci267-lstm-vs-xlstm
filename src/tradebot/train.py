"""Fit a model on the training split and return P(up) for every split.

Scalers are fit on training rows only. Deep models use early stopping on validation loss
and restore the best epoch; the test split is only ever used for prediction.
"""
from __future__ import annotations

import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from .models import LSTMClassifier, SLSTMClassifier, TransformerClassifier
from .splits import Split, make_windows

FIXED_POLICIES = ("buy_and_hold", "no_trade")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_predict(model_name: str, x: np.ndarray, y: np.ndarray, split: Split, window: int,
                cfg: dict, seed: int) -> dict[str, dict]:
    """Returns {"val": {"idx", "prob"}, "test": {...}} with row indices into x.

    All models are evaluated on the same rows (those with a full window of history), so the
    comparison is like-for-like.
    """
    set_seed(seed)
    scaler = StandardScaler().fit(x[split.train])
    xs = scaler.transform(x).astype(np.float32)

    if model_name in FIXED_POLICIES:
        value = 1.0 if model_name == "buy_and_hold" else 0.0
        fit = None
    elif model_name == "logistic":
        _, tr_idx = make_windows(xs, split.train, window)
        fit = LogisticRegression(C=1.0, max_iter=1000, random_state=seed).fit(xs[tr_idx], y[tr_idx])
    else:
        fit = _train_torch(model_name, xs, y, split, window, cfg, seed)

    out = {}
    for name in ("val", "test"):
        w, idx = make_windows(xs, getattr(split, name), window)
        if model_name in FIXED_POLICIES:
            prob = np.full(len(idx), value)
        elif model_name == "logistic":
            prob = fit.predict_proba(xs[idx])[:, 1]
        else:
            prob = _predict_torch(fit, w)
        out[name] = {"idx": idx, "prob": prob}
    return out


def build_model(name: str, n_features: int, window: int, cfg: dict) -> nn.Module:
    if name == "lstm":
        return LSTMClassifier(n_features, cfg["hidden"], cfg["layers"], cfg["dropout"], cfg.get("outputs", 1))
    if name == "transformer":
        return TransformerClassifier(n_features, window, cfg["d_model"], cfg["heads"],
                                     cfg["transformer_layers"], cfg["dropout"], cfg.get("outputs", 1))
    if name == "slstm":
        return SLSTMClassifier(n_features, cfg["hidden"], cfg["dropout"], cfg.get("outputs", 1))
    raise ValueError(f"unknown model: {name}")


def _train_torch(name: str, xs: np.ndarray, y: np.ndarray, split: Split, window: int,
                 cfg: dict, seed: int) -> nn.Module:
    xtr, itr = make_windows(xs, split.train, window)
    xva, iva = make_windows(xs, split.val, window)
    ytr = torch.tensor(y[itr], dtype=torch.float32)
    yva = torch.tensor(y[iva], dtype=torch.float32)
    xtr, xva = torch.from_numpy(xtr), torch.from_numpy(xva)

    model = build_model(name, xs.shape[1], window, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)

    best_loss, best_state, bad = float("inf"), None, 0
    for _ in range(cfg["epochs"]):
        model.train()
        # Shuffling *training windows* is fine: each window is a self-contained past->next-day sample.
        for b in torch.randperm(len(xtr), generator=gen).split(cfg["batch_size"]):
            opt.zero_grad()
            loss_fn(model(xtr[b]), ytr[b]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(xva), yva).item()
        if val_loss < best_loss - 1e-5:
            best_loss, bad = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def _predict_torch(model: nn.Module, w: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(w))).numpy()
