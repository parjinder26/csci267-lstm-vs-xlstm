"""Run a full experiment from a config file.

    python -m tradebot.run --config configs/default.yaml

Writes everything to reports/<run_name>_<timestamp>/:
  config.yaml, environment.json   - exactly what was run, data hash, package versions
  results.csv                     - one row per model x seed x split
  summary.csv                     - test-set mean/std across seeds
  ablation.csv                    - test metrics with a feature group removed
  cost_sensitivity.csv            - test metrics re-backtested at different costs
  equity_test.png, predictions_test.csv, ledgers/
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn
import torch
import yaml

from .backtest import classification, performance, run_backtest, signals_to_positions
from .data import file_hash, load_ohlcv
from .features import build_features, feature_columns
from .splits import chronological_split
from .train import fit_predict

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def evaluate(frame: pd.DataFrame, close: pd.Series, idx: np.ndarray, prob: np.ndarray,
             threshold: float, cost_bps: float, slippage_bps: float, initial_cash: float):
    rows = frame.iloc[idx]
    pos = signals_to_positions(prob, threshold)
    daily, ledger = run_backtest(rows.index, pos, rows["next_ret"].to_numpy(),
                                 close.loc[rows.index].to_numpy(), cost_bps, slippage_bps, initial_cash)
    metrics = {**classification(prob, rows["label"].to_numpy(), threshold), **performance(daily)}
    return metrics, daily, ledger


def run_models(cfg: dict, frame: pd.DataFrame, groups, log) -> tuple[list[dict], dict]:
    cols = feature_columns(frame)
    x = frame[cols].to_numpy(dtype=np.float64)
    y = frame["label"].to_numpy()
    split = chronological_split(len(frame), cfg["split"]["train"], cfg["split"]["val"])
    rows, preds = [], {}
    for model in cfg["models"]:
        seeds = cfg["seeds"] if model in ("lstm", "transformer", "logistic") else cfg["seeds"][:1]
        for seed in seeds:
            t0 = time.time()
            out = fit_predict(model, x, y, split, cfg["window"], cfg["training"], seed)
            preds[(model, seed)] = out
            for name in ("val", "test"):
                m, _, _ = evaluate(frame, cfg["_close"], out[name]["idx"], out[name]["prob"],
                                   cfg["strategy"]["threshold"], cfg["backtest"]["cost_bps"],
                                   cfg["backtest"]["slippage_bps"], cfg["backtest"]["initial_cash"])
                rows.append({"model": model, "seed": seed, "split": name, "features": "+".join(groups), **m})
            log(f"  {model:<12} seed {seed}  test sharpe {rows[-1]['sharpe']:+.2f}  "
                f"acc {rows[-1]['accuracy']:.3f}  ({time.time() - t0:.1f}s)")
    return rows, preds


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    test = df[df["split"] == "test"].drop(columns=["split", "seed", "features"])
    g = test.groupby("model", sort=False)
    mean, std = g.mean(), g.std().fillna(0)
    out = mean.copy()
    for c in ["accuracy", "sharpe", "annual_return", "total_return"]:
        out[c + "_std"] = std[c]
    out.insert(0, "seeds", g.size())
    return out


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(args.out) / f"{cfg['run_name']}_{datetime.now():%Y%m%d_%H%M%S}"
    (out_dir / "ledgers").mkdir(parents=True)
    log_file = (out_dir / "log.txt").open("w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")

    d = cfg["data"]
    ohlcv = load_ohlcv(d["source"], d["ticker"], d["start"], d["end"], d["cache_dir"])
    cfg["_close"] = ohlcv["close"]
    groups = cfg["features"]["groups"]
    frame = build_features(ohlcv, groups)
    split = chronological_split(len(frame), cfg["split"]["train"], cfg["split"]["val"])
    ix = frame.index
    log(f"{d['ticker']}: {len(frame)} rows {ix[0].date()} .. {ix[-1].date()}")
    log(f"  train {ix[split.train][0].date()}..{ix[split.train][-1].date()} | "
        f"val {ix[split.val][0].date()}..{ix[split.val][-1].date()} | "
        f"test {ix[split.test][0].date()}..{ix[split.test][-1].date()}")

    (out_dir / "config.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items() if k != "_close"}))
    (out_dir / "environment.json").write_text(json.dumps({
        "data_sha256_16": file_hash(d["source"], d["ticker"], d["start"], d["end"], d["cache_dir"]),
        "rows": len(frame), "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "platform": platform.platform(),
    }, indent=2))

    # 1. Main comparison
    log("\nMain comparison")
    rows, preds = run_models(cfg, frame, groups, log)
    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results.csv", index=False)
    summary = summarize(results)
    summary.to_csv(out_dir / "summary.csv")

    # Test equity curves (first seed), predictions and ledgers
    bt = cfg["backtest"]
    fig, ax = plt.subplots(figsize=(10, 5))
    pred_cols = {}
    for model in cfg["models"]:
        out = preds[(model, cfg["seeds"][0])]["test"]
        _, daily, ledger = evaluate(frame, cfg["_close"], out["idx"], out["prob"],
                                    cfg["strategy"]["threshold"], bt["cost_bps"], bt["slippage_bps"], bt["initial_cash"])
        ax.plot(daily.index, daily["equity"], label=model)
        ledger.to_csv(out_dir / "ledgers" / f"{model}.csv", index=False)
        pred_cols[model] = pd.Series(out["prob"], index=frame.index[out["idx"]])
    ax.set_title(f"{d['ticker']} test period, after costs (seed {cfg['seeds'][0]})")
    ax.set_ylabel("equity ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "equity_test.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(pred_cols).join(frame[["next_ret", "label"]]).to_csv(out_dir / "predictions_test.csv")

    # 2. Ablations: retrain learned models without one feature group
    learned = [m for m in cfg["models"] if m in ("logistic", "lstm", "transformer")]
    abl_rows = []
    for drop in cfg.get("ablations", []):
        kept = [g for g in groups if g != drop]
        log(f"\nAblation: without {drop}")
        sub = {**cfg, "models": learned}
        r, _ = run_models(sub, build_features(ohlcv, kept), kept, log)
        abl_rows += [{**row, "dropped": drop} for row in r]
    if abl_rows:
        abl = pd.DataFrame(abl_rows)
        abl = abl[abl["split"] == "test"].groupby(["dropped", "model"])[
            ["accuracy", "sharpe", "annual_return", "max_drawdown"]].mean()
        full = summary.loc[learned, ["accuracy", "sharpe", "annual_return", "max_drawdown"]]
        full.index = pd.MultiIndex.from_product([["(none)"], full.index], names=["dropped", "model"])
        pd.concat([full, abl]).to_csv(out_dir / "ablation.csv")

    # 3. Cost sensitivity: same test predictions, different total costs
    cost_rows = []
    for c in cfg.get("cost_sensitivity_bps", []):
        for (model, seed), out in preds.items():
            m, _, _ = evaluate(frame, cfg["_close"], out["test"]["idx"], out["test"]["prob"],
                               cfg["strategy"]["threshold"], c, 0.0, bt["initial_cash"])
            cost_rows.append({"cost_bps": c, "model": model, "seed": seed, **m})
    if cost_rows:
        cs = pd.DataFrame(cost_rows).groupby(["cost_bps", "model"], sort=False)[
            ["sharpe", "annual_return", "total_return", "trades"]].mean()
        cs.to_csv(out_dir / "cost_sensitivity.csv")

    pd.set_option("display.width", 160)
    log("\nTest-set summary (mean over seeds):")
    log(summary[["seeds", "accuracy", "up_rate", "sharpe", "sharpe_std", "annual_return",
                 "max_drawdown", "trades", "exposure"]].round(3).to_string())
    log(f"\nSaved to {out_dir}")
    log_file.close()
    return out_dir


if __name__ == "__main__":
    main()
