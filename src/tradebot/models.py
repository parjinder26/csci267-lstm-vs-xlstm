"""Sequence models. Each maps [batch, window, features] -> one logit (default) or `outputs` logits per row."""
from __future__ import annotations

import torch
from torch import nn


class LSTMClassifier(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32, layers: int = 1, dropout: float = 0.2, outputs: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, outputs))
        self.outputs = outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        y = self.head(out[:, -1])
        return y.squeeze(-1) if self.outputs == 1 else y


class TransformerClassifier(nn.Module):
    def __init__(self, n_features: int, window: int, d_model: int = 32, heads: int = 4,
                 layers: int = 2, dropout: float = 0.2, outputs: int = 1):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, outputs))
        self.outputs = outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.proj(x) + self.pos[:, -x.shape[1]:])
        y = self.head(h[:, -1])
        return y.squeeze(-1) if self.outputs == 1 else y


class SLSTMClassifier(nn.Module):
    """sLSTM cell from xLSTM (Beck et al., NeurIPS 2024), the cell TiRex (Auer et al., NeurIPS 2025) builds on.
    Same interface and roughly the same parameter count as LSTMClassifier, so only the cell changes:
      z = tanh(.)   i = exp(.)   f = sigmoid(.)   o = sigmoid(.)      (pre-activations: W x_t + R h_{t-1} + b)
      c_t = f c_{t-1} + i z      n_t = f n_{t-1} + i      h_t = o * c_t / n_t
    Exponential input gate, kept stable with a log-space stabiliser m_t = max(log f + m_{t-1}, log i), which
    rescales i and f by exp(-m_t); the ratio c/n (and so h) is unchanged. One head, full recurrent matrix R
    (memory mixing). Simplified: no multi-head block-diagonal R, no group norm / up-projection block."""

    def __init__(self, n_features: int, hidden: int = 32, dropout: float = 0.2, outputs: int = 1):
        super().__init__()
        self.hidden = hidden
        self.w = nn.Linear(n_features, 4 * hidden)              # input weights + bias, gates [z, i, f, o]
        self.r = nn.Linear(hidden, 4 * hidden, bias=False)       # recurrent weights (memory mixing)
        with torch.no_grad():                                    # start with the forget gate mostly open (like LSTM practice)
            self.w.bias[2 * hidden:3 * hidden].fill_(1.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, outputs))
        self.outputs = outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        H = self.hidden
        h = x.new_zeros(b, H)
        c = x.new_zeros(b, H)
        n = x.new_zeros(b, H)
        m = x.new_zeros(b, H)
        wx = self.w(x)                                           # [b, t, 4H]
        for s in range(t):
            z_, i_, f_, o_ = (wx[:, s] + self.r(h)).chunk(4, -1)
            log_f = nn.functional.logsigmoid(f_)
            m_new = torch.maximum(log_f + m, i_) if s else i_
            i = torch.exp(i_ - m_new)
            f = torch.exp(log_f + m - m_new) if s else torch.zeros_like(i)   # no old memory at step 0 (avoids inf * 0)
            c = f * c + i * torch.tanh(z_)
            n = f * n + i
            h = torch.sigmoid(o_) * c / n
            m = m_new
        y = self.head(h)
        return y.squeeze(-1) if self.outputs == 1 else y
