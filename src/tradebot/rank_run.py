"""Run the stock-ranking experiment: python -m tradebot.rank_run --config configs/rank_default.yaml

Backtest-only. Writes reports/<run_name>_<timestamp>/ with summary.csv (main table), ic_by_year.csv,
cost_sensitivity.csv, ablation.csv, daily_net.csv, equity_test.png, config.yaml, environment.json, log.txt.
"""
from __future__ import annotations

import argparse
import hashlib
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

from .backtest import TRADING_DAYS
from .data import synthetic_ohlcv, load_ohlcv
from .panel import build_panel, load_universe, open_to_open_return
from .portfolio import backtest_weights, block_bootstrap_ci, daily_ic, equal_weights, perf, topk_weights
from .rank_train import NEURAL, make_folds, score_model, valid_mask
from .universe import LARGE_CAP_2026

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LEARNED = ("ridge", "gbm", "lstm", "transformer")


def run_scores(cfg, panel, folds, models, log):
    out = {}
    for name in models:
        seeds = cfg["seeds"] if name in NEURAL or name == "random" else cfg["seeds"][:1]
        for seed in seeds:
            t0 = time.time()
            out[(name, seed)] = score_model(name, panel, folds, cfg["window"], cfg["training"], seed)
            log(f"  {name:<13} seed {seed}  ({time.time() - t0:.0f}s)")
    return out


def evaluate(scores_by_model, panel, days, pf, cost_bps):
    """Returns per-seed rows plus {model: mean daily net across seeds}."""
    rows, nets = [], {}
    for (name, seed), scores in scores_by_model.items():
        s = scores[days]
        w = topk_weights(s, pf["k"], pf["buffer"])
        bt = backtest_weights(w, panel.ret[days], cost_bps)
        ic = daily_ic(s, panel.ret[days])
        rows.append({"model": name, "seed": seed, "ic": ic["ic"].mean(), "rank_ic": ic["rank_ic"].mean(),
                     "ic_t": ic["ic"].mean() / ic["ic"].std() * np.sqrt(ic["ic"].notna().sum()),
                     **perf(bt["net"].to_numpy(), bt["turnover"].to_numpy())})
        nets.setdefault(name, []).append(bt["net"].to_numpy())
    return pd.DataFrame(rows), {k: np.mean(v, axis=0) for k, v in nets.items()}


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rank_default.yaml")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(args.out) / f"{cfg['run_name']}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    log_file = (out_dir / "log.txt").open("w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    d = cfg["data"]
    tickers = d.get("tickers") or LARGE_CAP_2026
    ohlcv, failed = load_universe(d["source"], tickers, d["start"], d["end"], d["cache_dir"], log)
    groups = cfg["features"]["groups"]
    panel = build_panel(ohlcv, groups)
    window = cfg["window"]
    folds = make_folds(panel.dates, cfg["walk_forward"]["first_test_year"], cfg["walk_forward"]["refit_years"],
                       cfg["walk_forward"]["val_years"], window)
    days = np.concatenate([f.test for f in folds])
    days = days[np.isfinite(panel.ret[days]).any(axis=1)]  # the last two days have no realized return yet
    log(f"{len(panel.tickers)} stocks, {len(panel.dates)} days, {len(panel.features)} features, failed: {failed}")
    log(f"Test {panel.dates[days[0]].date()} .. {panel.dates[days[-1]].date()}, folds {[f.label for f in folds]}")

    digest = hashlib.sha256()
    for t in panel.tickers:
        digest.update(pd.util.hash_pandas_object(ohlcv[t]).values.tobytes())
    (out_dir / "environment.json").write_text(json.dumps({
        "data_sha256_16": digest.hexdigest()[:16], "tickers": panel.tickers, "failed": failed,
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "pandas": pd.__version__, "sklearn": sklearn.__version__, "platform": platform.platform(),
    }, indent=2))

    log("\nScoring")
    scores = run_scores(cfg, panel, folds, cfg["models"], log)
    pf, cost = cfg["portfolio"], cfg["cost_bps"]
    rows, nets = evaluate(scores, panel, days, pf, cost)

    # Benchmarks use the same test days and the same stocks available each day.
    valid = valid_mask(panel, window)[days]
    ew = backtest_weights(equal_weights(valid), panel.ret[days], cost)
    bench = {"equal_weight": ew}
    if d.get("benchmark"):
        b = d["benchmark"]
        df = synthetic_ohlcv(d["start"], d["end"], seed=0) if d["source"] == "synthetic" \
            else load_ohlcv(d["source"], b, d["start"], d["end"], d["cache_dir"])
        r = open_to_open_return(df).reindex(panel.dates).to_numpy()[days][:, None]
        bench[b] = backtest_weights(np.ones_like(r), r, cost)

    g = rows.groupby("model", sort=False)
    table = g.mean(numeric_only=True).drop(columns="seed")
    table.insert(0, "seeds", g.size())
    table["sharpe_std"] = g["sharpe"].std().fillna(0)
    for name, net in nets.items():
        ex = net - ew["net"].to_numpy()
        lo, hi = block_bootstrap_ci(ex)
        table.loc[name, ["excess_annual", "excess_lo95", "excess_hi95"]] = ex.mean() * TRADING_DAYS, lo, hi
    for name, bt in bench.items():
        table.loc[name, ["seeds"]] = 1
        for k, v in perf(bt["net"].to_numpy(), bt["turnover"].to_numpy()).items():
            table.loc[name, k] = v
    table.to_csv(out_dir / "summary.csv")

    daily = pd.DataFrame(nets, index=panel.dates[days])
    for name, bt in bench.items():
        daily[name] = bt["net"].to_numpy()
    daily.to_csv(out_dir / "daily_net.csv")

    fig, ax = plt.subplots(figsize=(10, 5))
    for c in daily:
        ax.plot(daily.index, (1 + daily[c]).cumprod(), label=c, lw=2 if c in bench else 1)
    ax.set_yscale("log")
    ax.set_title(f"Top-{pf['k']} portfolios after {cost:g} bps costs (biased universe: compare to equal_weight)")
    ax.set_ylabel("growth of $1 (log)")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "equity_test.png", dpi=130)
    plt.close(fig)

    years = panel.dates[days].year
    ic_rows = []
    for (name, seed), s in scores.items():
        ic = daily_ic(s[days], panel.ret[days])
        ic_rows.append(ic.groupby(years)["rank_ic"].mean().rename((name, seed)))
    by_year = pd.DataFrame(ic_rows)
    by_year.index = pd.MultiIndex.from_tuples(by_year.index, names=["model", "seed"])
    by_year.groupby("model", sort=False).mean().to_csv(out_dir / "ic_by_year.csv")

    cs = []
    for c in cfg.get("cost_sensitivity_bps", []):
        r, _ = evaluate(scores, panel, days, pf, c)
        cs.append(r.groupby("model", sort=False)[["annual_return", "sharpe"]].mean().assign(cost_bps=c))
    if cs:
        pd.concat(cs).reset_index().to_csv(out_dir / "cost_sensitivity.csv", index=False)

    abl = []
    learned = [m for m in cfg["models"] if m in LEARNED]
    for drop in cfg.get("ablations", []):
        kept = [x for x in groups if x != drop]
        log(f"\nAblation: without {drop}")
        sub = build_panel(ohlcv, kept)
        r, _ = evaluate(run_scores(cfg, sub, folds, learned, log), sub, days, pf, cost)
        abl.append(r.groupby("model", sort=False)[["ic", "rank_ic", "sharpe", "annual_return"]].mean().assign(dropped=drop))
    if abl:
        full = rows[rows["model"].isin(learned)].groupby("model", sort=False)[["ic", "rank_ic", "sharpe", "annual_return"]].mean()
        pd.concat([full.assign(dropped="(none)")] + abl).reset_index().to_csv(out_dir / "ablation.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    log("\nTest results, walk-forward:")
    log(table.round(4).to_string())
    log(f"\nSaved to {out_dir}")
    log_file.close()
    return out_dir


if __name__ == "__main__":
    main()
