"""Attn-LOB as released by the paper's authors, with its input scaling and labels.

Guo, Lin and Huang (2023) describe the network only as a figure. The layer list here
is a PyTorch port of the authors' released Keras model (``get_lob_model`` in their
public repository), and its trainable-parameter count equals the 176,320 reported in
the paper's Table I:

- three convolution stages that fold the 40 book columns to one
  (``32@1x2`` stride 2, ``32@1x5`` stride 5, ``32@1x4``), each followed by two
  ``32@4x1`` convolutions along time, LeakyReLU(0.01) throughout;
- an inception module of three 64-channel branches (``1x1 -> 3x1``, ``1x1 -> 5x1``,
  ``maxpool 3x1 -> 1x1``) concatenated to 192 channels;
- one multi-head attention layer (10 heads of width 16) in which only the *latest*
  time step is the query and all ``T`` steps are keys and values, projected to the
  64-number "LOB state" that the RL agent consumes;
- for pre-training only, one linear layer from the 64 numbers to three classes.

There is no batch norm, layer norm, residual connection or dropout. Weights start from
the Keras defaults the released model used (Glorot-uniform kernels, zero biases); with
PyTorch's own defaults the signal shrinks through the eleven stacked layers and the
network takes far longer to start learning.

Input scaling follows the paper's section III-B2. Prices are first made stationary as
in the released code (each price divided by that row's mid-price, minus one) and then
z-scored per column; sizes are max-normed per column. The z-score mean and deviation
are fitted on the training dates only and stored with the weights, and the size maximum
is taken inside each input window, so nothing is fitted on later data. (The released
code leaves its z-score commented out, which feeds the network price inputs near 1e-4
next to sizes near 1; the paper's text is followed here.) Labels follow the paper's
equations 5-7 as implemented by the authors: the mean of the next ``k`` mid-prices
against the mean of the last ``k``, with a fixed relative threshold.

Column layout is the paper's equation 1: ask price, ask size, bid price, bid size per
level, best level first.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import Tensor, nn

WINDOW = 50
HORIZON = 10
ALPHA = 1e-5
UP, STATIONARY, DOWN = 0, 1, 2
CHECKPOINT_FORMAT = "marketmaker-attn-lob-v1"
PAPER_PARAMETERS = 176_320
PRICE_CLIP = 10.0


def _same_time_conv(channels_in: int, channels_out: int, kernel: int) -> nn.Sequential:
    """Convolution along time with TensorFlow ``padding='same'`` (extra pad at the end)."""
    total = kernel - 1
    before = total // 2
    return nn.Sequential(
        nn.ZeroPad2d((0, 0, before, total - before)),
        nn.Conv2d(channels_in, channels_out, (kernel, 1)),
        nn.LeakyReLU(0.01),
    )


def _fold_stage(channels_in: int, width: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels_in, 32, (1, width), stride=(1, stride)),
        nn.LeakyReLU(0.01),
        _same_time_conv(32, 32, 4),
        _same_time_conv(32, 32, 4),
    )


class LatestQueryAttention(nn.Module):
    """Keras ``MultiHeadAttention(num_heads, key_dim, output_shape)`` with one query."""

    def __init__(self, dim: int, heads: int, key_dim: int, out_dim: int) -> None:
        super().__init__()
        self.heads = heads
        self.key_dim = key_dim
        inner = heads * key_dim
        self.query = nn.Linear(dim, inner)
        self.key = nn.Linear(dim, inner)
        self.value = nn.Linear(dim, inner)
        self.out = nn.Linear(inner, out_dim)

    def forward(self, sequence: Tensor) -> tuple[Tensor, Tensor]:
        batch, steps, _ = sequence.shape
        shape = (batch, -1, self.heads, self.key_dim)
        query = self.query(sequence[:, -1:, :]).view(shape).transpose(1, 2)
        key = self.key(sequence).view(shape).transpose(1, 2)
        value = self.value(sequence).view(shape).transpose(1, 2)
        scores = (query / self.key_dim**0.5) @ key.transpose(-1, -2)  # (B, H, 1, T)
        weights = scores.softmax(dim=-1)
        mixed = (weights @ value).transpose(1, 2).reshape(batch, self.heads * self.key_dim)
        return self.out(mixed), weights.view(batch, self.heads, steps)


class AttnLOB(nn.Module):
    """Input ``(batch, T, 40)`` scaled book windows; output 64 numbers or 3 logits."""

    def __init__(self, latent_dim: int = 64, heads: int = 10, key_dim: int = 16) -> None:
        super().__init__()
        self.embed_dim = latent_dim
        self.fold = nn.Sequential(
            _fold_stage(1, 2, 2), _fold_stage(32, 5, 5), _fold_stage(32, 4, 1)
        )
        self.branch_3 = nn.Sequential(
            nn.Conv2d(32, 64, 1), nn.LeakyReLU(0.01), _same_time_conv(64, 64, 3)
        )
        self.branch_5 = nn.Sequential(
            nn.Conv2d(32, 64, 1), nn.LeakyReLU(0.01), _same_time_conv(64, 64, 5)
        )
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)), nn.Conv2d(32, 64, 1), nn.LeakyReLU(0.01)
        )
        self.attention = LatestQueryAttention(192, heads, key_dim, latent_dim)
        self.classifier = nn.Linear(latent_dim, 3)
        for module in self.modules():
            if isinstance(module, nn.Conv2d | nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def _encode(self, windows: Tensor) -> tuple[Tensor, Tensor]:
        if windows.dim() != 3 or windows.shape[-1] != 40:
            raise ValueError("expected windows shaped (batch, T, 40)")
        folded = self.fold(windows.unsqueeze(1))  # (B, 32, T, 1)
        mixed = torch.cat(
            [self.branch_3(folded), self.branch_5(folded), self.branch_pool(folded)], dim=1
        )
        return self.attention(mixed.squeeze(-1).transpose(1, 2))  # type: ignore[no-any-return]

    def forward_features(self, windows: Tensor) -> Tensor:
        """The 64-number LOB state handed to the RL agent."""
        return self._encode(windows)[0]

    def attention_weights(self, windows: Tensor) -> Tensor:
        """``(batch, heads, T)`` weight of each past step for the latest step."""
        return self._encode(windows)[1]

    def forward(self, windows: Tensor) -> Tensor:
        return self.classifier(self.forward_features(windows))  # type: ignore[no-any-return]

    def backbone_parameters(self) -> int:
        """Trainable parameters without the pre-training classifier (paper: 176,320)."""
        head = sum(p.numel() for p in self.classifier.parameters())
        return sum(p.numel() for p in self.parameters()) - head


# -- input scaling ------------------------------------------------------------------
def stationary_prices(lob: np.ndarray) -> np.ndarray:
    """``(n, 20)`` price columns as ``price / mid - 1`` (ask, bid per level).

    ``lob`` is ``(n, 40)`` in the equation-1 layout. Rows without a two-sided best quote
    give zeros; callers must not use such rows.
    """
    lob = np.asarray(lob, dtype=np.float64)
    mid = (lob[:, 0] + lob[:, 2]) / 2.0
    safe = np.where(mid > 0, mid, 1.0)
    return np.where(mid[:, None] > 0, lob[:, 0::2] / safe[:, None] - 1.0, 0.0)


def fit_price_stats(lob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean and deviation of the stationary prices. Fit on training rows only."""
    prices = stationary_prices(lob)
    if not len(prices):
        raise ValueError("no rows to fit the price scaling on")
    return prices.mean(axis=0), prices.std(axis=0) + 1e-7


def scale_rows(lob: np.ndarray, price_mean: np.ndarray, price_std: np.ndarray) -> np.ndarray:
    """Row-wise price scaling; sizes are left in shares for :func:`gather_windows`.

    Scores are clipped to +-``PRICE_CLIP`` deviations: a later day can sit far outside
    the training range (a much wider spread), and an unbounded input would swamp the
    network rather than inform it.
    """
    out = np.asarray(lob, dtype=np.float64).copy()
    scores = (stationary_prices(lob) - price_mean) / price_std
    out[:, 0::2] = np.clip(scores, -PRICE_CLIP, PRICE_CLIP)
    return out.astype(np.float32)


def window_size_max(lob: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """``(n, 20)`` largest size per size column over rows ``i - window + 1 .. i``.

    The first ``window - 1`` rows have no full window and get zeros.
    """
    sizes = np.asarray(lob, dtype=np.float32)[:, 1::2]
    out = np.zeros_like(sizes)
    if len(sizes) >= window:
        out[window - 1 :] = sliding_window_view(sizes, window, axis=0).max(axis=-1)
    return out


def window_price_inputs(lob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows for ``price_reference="window"``: unscaled ``price / mid - 1`` in the price
    columns (sizes in shares) as float32, and each row's mid-price as float64."""
    out = np.asarray(lob, dtype=np.float64).copy()
    mid = (out[:, 0] + out[:, 2]) / 2.0
    out[:, 0::2] = stationary_prices(lob)
    return out.astype(np.float32), mid


def fit_size_stats(lob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean and deviation of ``log(1 + size)``. Fit on training rows only."""
    logs = np.log1p(np.asarray(lob, dtype=np.float64)[:, 1::2])
    if not len(logs):
        raise ValueError("no rows to fit the size scaling on")
    return logs.mean(axis=0), logs.std(axis=0) + 1e-7


def log_sizes(
    rows: np.ndarray, lob: np.ndarray, size_mean: np.ndarray, size_std: np.ndarray
) -> np.ndarray:
    """``rows`` with its size columns replaced by z-scored ``log(1 + size)``.

    The paper's max-norm divides every size column by its own largest value in the
    window. Displayed sizes are heavy-tailed, so one large order shrinks the other 49
    rows towards zero, and the bid and ask columns get different divisors, which
    distorts their ratio. On a log scale the difference between the bid and ask columns
    *is* the order-book imbalance, and a fixed scale fitted on the training dates keeps
    columns comparable. Pair with a size maximum of ones in :func:`gather_windows`.
    """
    out = np.array(rows, dtype=np.float32, copy=True)
    logs = np.log1p(np.asarray(lob, dtype=np.float64)[:, 1::2])
    out[:, 1::2] = np.clip((logs - size_mean) / size_std, -PRICE_CLIP, PRICE_CLIP)
    return out


def gather_windows(
    scaled: Tensor,
    size_max: Tensor,
    ends: Tensor,
    window: int = WINDOW,
    anchor: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Scaled windows ``(batch, window, 40)`` ending at the given row indices.

    ``scaled`` is :func:`scale_rows` output and ``size_max`` is :func:`window_size_max`
    output, both as tensors for the same rows. Every window must lie inside one session.

    With ``anchor = (mid, price_mean, price_std)`` the rows come from
    :func:`window_price_inputs` instead, and every price in a window is expressed
    against the mid-price of the window's *latest* row (``price / mid_latest - 1``)
    before the z-score. The released code divides each row by its own mid, which
    removes the price path from the input; with one reference per window the network
    can see how the mid moved over the lookback. Only rows at or before the latest row
    are used either way.
    """
    offsets = torch.arange(-window + 1, 1, device=ends.device)
    rows = ends[:, None] + offsets
    windows = scaled[rows]
    if anchor is not None:
        mid, price_mean, price_std = anchor
        latest = mid[ends]
        safe = torch.where(latest > 0, latest, torch.ones_like(latest))
        drift = ((mid[rows] - latest[:, None]) / safe[:, None]).to(windows.dtype)
        own = windows[:, :, 0::2]
        prices = own + drift[:, :, None] * (1.0 + own)
        windows[:, :, 0::2] = ((prices - price_mean) / price_std).clamp(-PRICE_CLIP, PRICE_CLIP)
    peak = size_max[ends]
    scale = torch.where(peak > 0, peak, torch.ones_like(peak))
    windows[:, :, 1::2] = windows[:, :, 1::2] / scale[:, None, :]
    return windows


def fit_window_price_stats(
    rows: Tensor, mid: Tensor, ends: Tensor, window: int = WINDOW, batch: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean and deviation of ``price / mid_latest - 1`` over the given
    windows. Pass training windows only."""
    if not len(ends):
        raise ValueError("no windows to fit the price scaling on")
    zero = torch.zeros(rows.shape[1] // 2, dtype=torch.float64)
    one = torch.ones_like(zero)
    total = torch.zeros_like(zero)
    squares = torch.zeros_like(zero)
    count = 0
    for chunk in torch.split(ends, batch):
        offsets = torch.arange(-window + 1, 1)
        index = chunk[:, None] + offsets
        own = rows[index][:, :, 0::2].double()
        drift = (mid[index] - mid[chunk][:, None]) / mid[chunk][:, None]
        prices = (own + drift[:, :, None] * (1.0 + own)).reshape(-1, len(zero))
        total += prices.sum(dim=0)
        squares += (prices * prices).sum(dim=0)
        count += len(prices)
    mean = total / count
    deviation = (squares / count - mean * mean).clamp(min=0.0).sqrt() + 1e-7 * one
    return mean.numpy(), deviation.numpy()


# -- labels ---------------------------------------------------------------------------
def relative_move(mid: np.ndarray, horizon: int = HORIZON, base: str = "past-mean") -> np.ndarray:
    """``(mean of next k mids - base) / base``.

    The next ``k`` are rows ``t + 1 .. t + k``. With ``base="past-mean"`` (the paper's
    equations as coded by the authors) the base is the mean of rows ``t - k + 1 .. t``;
    part of that move has already happened by row ``t``. With ``base="last-mid"`` the
    base is the mid of row ``t`` itself, so the label is only what happens next.
    Rows without both get NaN. Call once per session so nothing spans two days.
    """
    if base not in ("past-mean", "last-mid"):
        raise ValueError("base must be 'past-mean' or 'last-mid'")
    mid = np.asarray(mid, dtype=np.float64)
    out = np.full(len(mid), np.nan)
    if len(mid) < 2 * horizon:
        return out
    means = sliding_window_view(mid, horizon).mean(axis=-1)  # means[j] = mid[j .. j+k-1]
    future = means[horizon:]  # starts at t + 1
    if base == "past-mean":
        past = means[: len(mid) - 2 * horizon + 1]  # ends at t = j + k - 1
    else:
        past = mid[horizon - 1 : len(mid) - horizon]
    out[horizon - 1 : len(mid) - horizon] = (future - past) / past
    return out


def direction_labels(move: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """0 up, 1 stationary, 2 down; -1 where the move is undefined.

    A move of exactly zero is always stationary, also when ``alpha`` is zero (which the
    balanced threshold becomes once a third of the moves are exactly zero).
    """
    labels = np.full(len(move), -1, dtype=np.int64)
    known = ~np.isnan(move)
    labels[known] = STATIONARY
    with np.errstate(invalid="ignore"):
        labels[known & (move >= alpha) & (move > 0)] = UP
        labels[known & (move <= -alpha) & (move < 0)] = DOWN
    return labels
