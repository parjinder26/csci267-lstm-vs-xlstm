# LSTM vs. xLSTM (sLSTM) for Intraday S&P 500 Moves

**Parjinder Singh** · CSCI 267 Deep Learning, Fall 2026 · Graduate project

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/parjinder26/csci267-lstm-vs-xlstm/blob/main/notebooks/colab_overview.ipynb)

**Backtest-only research code.** Nothing here places trades, and no result here is trading advice.

## Research question

Every 5 minutes during the trading session, will the S&P 500 move **+10 points first**, **−10 points first**, or **neither** within the next 30 minutes?
Does replacing a plain LSTM cell with the **sLSTM** cell (exponential gating) that TiRex builds on lower the test log loss, with the same data, splits, seeds and training budget?

**Hypothesis (fixed before the run):** the sLSTM gets lower test log loss than the LSTM.

| | Paper | Role here |
|---|---|---|
| Foundational | Hochreiter & Schmidhuber (1997). Long Short-Term Memory. *Neural Computation* 9(8). [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735) | Baseline: `LSTMClassifier` |
| Recent | Auer, Podest, Klotz, Böck, Klambauer & Hochreiter (2025). TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning. *NeurIPS 2025*. [arXiv:2505.23719](https://arxiv.org/abs/2505.23719) | Modification: `SLSTMClassifier` |
| Supporting | Beck et al. (2024). xLSTM: Extended Long Short-Term Memory. *NeurIPS 2024*. [arXiv:2405.04517](https://arxiv.org/abs/2405.04517) | Defines the sLSTM equations |

## Main result (`results/move_slstm_year/`)

One year of S&P 500 index 5-minute bars (17,927 decision rows, 250 trading days), walk-forward in 6 folds, **120 test days** (2026-05-06 to 2026-10-26), mean over seeds. Points are net of a 0.75-point cost per trade.

| Model | Seeds | Test log loss ↓ | Hit rate | Alerts/day | Net points (± SD over seeds) |
|---|---|---|---|---|---|
| Base rate (class frequencies) | 1 | 1.052 | – | 0 | 0 |
| Random alerts | 5 | 1.505 | 38% | 3.0 | −290 ± 223 |
| Logistic regression | 1 | 0.891 | 52% | 1.5 | +103 |
| Gradient-boosted trees | 5 | 0.895 | 40% | 2.6 | −351 |
| **LSTM (baseline)** | 5 | 0.884 | 46% | 1.6 | −86 ± 91 |
| **sLSTM (modification)** | 5 | **0.883** | 45% | 1.3 | −83 ± 40 |
| Transformer | 5 | 0.894 | 46% | 1.5 | −14 ± 88 |

The sLSTM's log loss is 0.0014 lower than the LSTM's on average, and lower on 3 of 5 seeds (paired t = −1.53, 4 df), so the difference is not statistically reliable.
Its profit varies much less across seeds (SD 40 vs 91), but no model has a profit that is clearly above zero.
On the free Yahoo replication (`results/colab_demo/`, 40 test days from 2026-10-05 to 2026-11-30, including the days after 2026-11-10 that the main run never saw), the sLSTM again has the lowest log loss (0.999 vs LSTM 1.023, 3 seeds).

## Setup

Python 3.11+ (tested with Python 3.13.1, PyTorch 2.14.1, scikit-learn 1.9.1, pandas 3.0.6, NumPy 2.5.4).

```bash
git clone https://github.com/parjinder26/csci267-lstm-vs-xlstm.git
cd csci267-lstm-vs-xlstm
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q          # 134 tests, about 15 s
```

## Data access

| Data | Used for | How to get it |
|---|---|---|
| E-mini S&P 500 futures (`ES=F`) 5-minute bars, Yahoo Finance | Colab notebook and `configs/colab_demo.yaml` | Free. Downloaded automatically by `tradebot.futures_data` (Yahoo keeps only about the last 60 days) |
| S&P 500 index 1-minute prices, Skylit Atlas API | Main experiment, `configs/move_slstm_year.yaml` | **Private, not included.** Licensed for personal research; the API terms do not allow sharing the data. Fetching it needs your own Skylit API key: `python -m tradebot.skylit_store --prices --from 2025-11-10 --to 2026-11-10` |

Data: Skylit ([skylit.ai](https://skylit.ai)). Because the main data cannot be shared, the exact summary tables, per-seed results, config and log of the main run are committed in `results/`.

## Reproduce

```bash
# Main experiment (needs the private SPX data in data/private_skylit/; about 9 minutes on an M1 CPU)
.venv/bin/python -m tradebot.move_model --config configs/move_slstm_year.yaml

# Public replication on free Yahoo ES data (about 2 minutes); also what the Colab notebook runs
.venv/bin/python -m tradebot.move_model --config configs/colab_demo.yaml
```

Each run writes `reports/<run_name>_<timestamp>/` with `summary.csv`, `results_by_seed.csv`, `alerts.csv` (every test trade), the exact `config.yaml` and `log.txt`.

## How it works

| Step | Where | Details |
|---|---|---|
| Bars | `futures_data.py`, `move_model.private_spx_bars` | 5-minute session bars, New York time; Yahoo bad prints and contract rolls repaired |
| Features | `features.py`, `move_model.session_features` | Returns, volatility, trend, candle shape, distance to open/VWAP/day high-low/opening range/previous day, time of day. Row *t* uses only bars up to *t* |
| Label | `move_model.label_moves` | Enter at the next bar's open; class = which of +10 / −10 is hit first within 6 bars (30 min), else "none". A bar that touches both is labelled "none" and scored as a stopped trade |
| Models | `models.py` | `LSTMClassifier` (PyTorch `nn.LSTM`, 32 units), `SLSTMClassifier` (written for this project, 32 units, about the same parameter count), `TransformerClassifier` (2 layers, 4 heads, width 32); scikit-learn logistic regression and gradient boosting |
| Input | `move_model._windows` | The last 12 bars (one hour) |
| Training | `move_model._fit_neural` | AdamW, lr 0.001, weight decay 0.001, batch 64, up to 40 epochs, early stopping on validation loss (patience 6), gradient clipping 1.0 |
| Walk-forward | `move_model.day_folds` | Expanding training window; 100 train / 20 validation / 20 test days, rolled forward 20 days. Scaler fitted on training rows only |
| Trading rule | `move_model.alerts`, `pick_threshold` | Alert when P(up) or P(down) passes a threshold picked on **validation days only**; one trade at a time, at most 3 per day; exit at ±10 or after 30 minutes |

### The sLSTM cell (`src/tradebot/models.py`)

Following Beck et al. (2024), with pre-activations from `W x_t + R h_{t-1} + b`:
`z = tanh`, `i = exp` (exponential input gate), `f = sigmoid`, `o = sigmoid`;
`c_t = f c_{t-1} + i z`, `n_t = f n_{t-1} + i`, `h_t = o * c_t / n_t`.
A log-space stabilizer `m_t = max(log f + m_{t-1}, log i)` prevents overflow without changing `h_t`.
Simplifications versus TiRex: a single cell with one head (full recurrent matrix), no block-diagonal multi-head memory, no group norm or up-projection block, no patching, no Contiguous Patch Masking, and no pretraining (trained from scratch on this task). `tests/test_slstm.py` checks it against the unstabilized equations, for finite outputs on huge inputs, for no use of later bars, and for matching the LSTM's size.

## What is reused and what is mine

- **Reused:** PyTorch (`nn.LSTM`, `nn.TransformerEncoder`, AdamW), scikit-learn (logistic regression, histogram gradient boosting, `StandardScaler`), pandas/NumPy, yfinance for Yahoo data, and the sLSTM *equations* from Beck et al. (2024). No pretrained weights and no code from the xLSTM or TiRex repositories are used.
- **Written for this project:** the sLSTM implementation, labels, features, walk-forward evaluation, threshold selection, trading-rule backtest, Yahoo data repair, the Skylit data loader, and all tests.

## Compute

Apple M1 laptop (8 CPU cores, 8 GB RAM), CPU only. The main experiment took 524 seconds for all models, folds and seeds.

## Repository map

```
configs/move_slstm_year.yaml   main experiment (frozen before the sLSTM result)
configs/colab_demo.yaml        public replication on Yahoo data
notebooks/colab_overview.ipynb Colab walkthrough with saved outputs
results/                       committed outputs of both runs
src/tradebot/models.py         LSTM, sLSTM, Transformer
src/tradebot/move_model.py     labels, features, walk-forward, training, backtest
tests/                         unit tests (leakage, labels, folds, sLSTM)
docs/flyer/                    presentation preview flyer
```

Earlier stages of the project are kept for the record: the daily SPY model (`run.py`, `configs/default.yaml`, where every model learned "the market usually goes up"), futures and opening-range strategy tests (`futures_*.py`, `ib_*.py`, `popular_strategies.py`, `docs/STRATEGY_IB.md`), a live alert script (`move_live.py`), and an experiment adding options-positioning features (`trinity_features.py`, `configs/move_trinity_year.yaml`). They are not part of the reported comparison.
