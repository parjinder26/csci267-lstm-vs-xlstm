"""Run the day-trading experiment: python -m tradebot.futures_run --config configs/futures_60m.yaml

Backtest-only. Writes reports/<run_name>_<timestamp>/ with summary.csv, by_fold.csv, cost_sensitivity.csv,
ablation.csv, daily_pnl.csv, equity_test.png, config.yaml, environment.json and log.txt.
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
import torch
import yaml

from .futures_bot import FIXED, NEURAL, backtest, build_dataset, daily_pnl, make_folds, metrics, positions, prop_sim, score_fold, select_threshold, skip_days
from .futures_data import clean_bars, load_bars, quarantine_days
from .portfolio import block_bootstrap_ci

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NO_THRESHOLD = FIXED


def run_model(name, ds, folds, cfg, seed, cost_points, spec):
    """Concatenated out-of-sample scores, positions and rows for one model and seed."""
    rows, pos, scores, labels = [], [], [], []
    for f in folds:
        val_s, test_s = score_fold(name, ds, f, cfg["window"], cfg["training"], seed)
        th = 0.0
        if name not in NO_THRESHOLD:
            th = select_threshold(val_s, ds, f.val, cost_points, spec["point_value"], spec["contracts"], cfg["threshold_quantiles"])
        rows.append(f.test)
        pos.append(positions(test_s, th))
        scores.append(test_s)
        labels += [f.label] * len(f.test)
    return np.concatenate(rows), np.concatenate(pos), np.concatenate(scores), np.array(labels)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/futures_60m.yaml")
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

    d, spec, minutes = cfg["data"], cfg["contract"], cfg["data"]["minutes"]
    raw = load_bars(d["symbol"], d["interval"], d["cache_dir"], d.get("end"))
    bars, report = clean_bars(raw, minutes)
    log(f"{d['symbol']} {d['interval']}: {len(bars)} bars {bars.index[0]} .. {bars.index[-1]}")
    log(f"Repaired {len(report['bad_prints'])} bad prints {report['bad_prints'][:6]}")
    log(f"Joined {len(report['rolls'])} roll gaps {report['rolls'][:8]}")
    groups = cfg["features"]["groups"]
    skipped = quarantine_days(report)
    log(f"Skipping {len(skipped)} days with unreliable data")
    ds = skip_days(build_dataset(bars, groups, minutes), skipped)
    folds = make_folds(ds, cfg["walk_forward"]["min_train_days"], cfg["walk_forward"]["val_days"],
                       cfg["walk_forward"]["test_days"], cfg["window"])
    log(f"{ds.tradable.sum()} tradable bars of {len(ds.index)}, {len(ds.columns)} features, folds: {[f.label for f in folds]}")
    cost_points = spec["slippage_ticks_per_side"] * spec["tick_size"] + spec["commission_per_side"] / spec["point_value"]
    log(f"Cost per side: {cost_points:.3f} points (${cost_points * spec['point_value']:.2f} per contract). Assumed, not measured.")

    (out_dir / "environment.json").write_text(json.dumps({
        "data_sha256_16": hashlib.sha256(pd.util.hash_pandas_object(raw).values.tobytes()).hexdigest()[:16],
        "cleaning": report, "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(),
    }, indent=2))

    results, nets = [], {}
    fold_rows = []
    store = {}
    log("\nScoring")
    for name in cfg["models"]:
        seeds = cfg["seeds"] if name in NEURAL or name == "random" else cfg["seeds"][:1]
        for seed in seeds:
            t0 = time.time()
            rows, pos, scores, labels = run_model(name, ds, folds, cfg, seed, cost_points, spec)
            res = backtest(ds, rows, pos, cost_points, spec["point_value"], spec["contracts"])
            m = metrics(res, scores, ds.y[rows])
            p = cfg["prop_sim"]
            m.update(prop_sim(res, p["target"], p["max_loss"], p["daily_loss"], p["consistency"]))
            results.append({"model": name, "seed": seed, **m})
            nets.setdefault(name, []).append(daily_pnl(res))
            store[(name, seed)] = (rows, pos)
            for lab in np.unique(labels):
                fold_rows.append({"model": name, "seed": seed, "fold": lab, "net_usd": res.loc[labels == lab, "net"].sum()})
            log(f"  {name:<14} seed {seed}  net ${m['net_usd']:>9,.0f}  sharpe {m['sharpe']:+.2f}  ({time.time() - t0:.0f}s)")

    table = pd.DataFrame(results)
    g = table.groupby("model", sort=False)
    summary = g.mean(numeric_only=True).drop(columns="seed")
    summary.insert(0, "seeds", g.size())
    summary["net_usd_std"] = g["net_usd"].std().fillna(0)
    daily = pd.DataFrame({k: pd.concat(v, axis=1).mean(axis=1) for k, v in nets.items()})
    for name in daily:
        lo, hi = block_bootstrap_ci(daily[name].to_numpy(), block=5)
        summary.loc[name, ["annual_usd_lo95", "annual_usd_hi95"]] = lo, hi
    summary.to_csv(out_dir / "summary.csv")
    table.to_csv(out_dir / "results_by_seed.csv", index=False)
    daily.to_csv(out_dir / "daily_pnl.csv")
    pd.DataFrame(fold_rows).groupby(["model", "fold"], sort=False)["net_usd"].mean().unstack().to_csv(out_dir / "by_fold.csv")

    fig, ax = plt.subplots(figsize=(10, 5))
    for c in daily:
        ax.plot(daily.index, daily[c].cumsum(), label=c)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"{d['symbol']} {d['interval']} day trading, walk-forward, after assumed costs ({spec['contracts']} {spec['name']})")
    ax.set_ylabel("cumulative net P&L ($)")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "equity_test.png", dpi=130)
    plt.close(fig)

    cs = []
    for ticks in cfg.get("slippage_sensitivity_ticks", []):
        c = ticks * spec["tick_size"] + spec["commission_per_side"] / spec["point_value"]
        for (name, seed), (rows, pos) in store.items():
            r = backtest(ds, rows, pos, c, spec["point_value"], spec["contracts"])
            cs.append({"slippage_ticks": ticks, "model": name, "seed": seed, "net_usd": r["net"].sum()})
    if cs:
        pd.DataFrame(cs).groupby(["slippage_ticks", "model"], sort=False)["net_usd"].mean().unstack(0).to_csv(out_dir / "cost_sensitivity.csv")

    abl = []
    learned = [m for m in cfg["models"] if m not in NO_THRESHOLD]
    for drop in cfg.get("ablations", []):
        kept = [x for x in groups if x != drop]
        sub = skip_days(build_dataset(bars, kept, minutes), skipped)
        subf = make_folds(sub, cfg["walk_forward"]["min_train_days"], cfg["walk_forward"]["val_days"],
                          cfg["walk_forward"]["test_days"], cfg["window"])
        log(f"\nAblation: without {drop}")
        for name in learned:
            for seed in (cfg["seeds"] if name in NEURAL else cfg["seeds"][:1]):
                rows, pos, scores, _ = run_model(name, sub, subf, cfg, seed, cost_points, spec)
                m = metrics(backtest(sub, rows, pos, cost_points, spec["point_value"], spec["contracts"]), scores, sub.y[rows])
                abl.append({"dropped": drop, "model": name, "seed": seed, "net_usd": m["net_usd"], "sharpe": m["sharpe"], "ic": m.get("ic")})
                log(f"  {name:<14} seed {seed}  net ${m['net_usd']:>9,.0f}")
    if abl:
        full = table[table["model"].isin(learned)].assign(dropped="(none)")[["dropped", "model", "seed", "net_usd", "sharpe", "ic"]]
        pd.concat([full, pd.DataFrame(abl)]).groupby(["dropped", "model"], sort=False)[["net_usd", "sharpe", "ic"]].mean().to_csv(out_dir / "ablation.csv")

    pd.set_option("display.width", 220, "display.max_columns", 40)
    log("\nOut-of-sample results (mean across seeds), walk-forward:")
    log(summary[["seeds", "net_usd", "net_usd_std", "gross_usd", "cost_usd", "sharpe", "max_dd_usd", "sides_per_day", "time_in_market",
                 "bar_win_rate", "ic", "rank_ic", "prop_passed", "prop_failed", "annual_usd_lo95", "annual_usd_hi95"]].round(3).to_string())
    log(f"\nSaved to {out_dir}")
    log_file.close()
    return out_dir


if __name__ == "__main__":
    main()
