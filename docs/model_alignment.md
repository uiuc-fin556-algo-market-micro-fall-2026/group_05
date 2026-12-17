# Model alignment with the reference paper

Reference: Guo, Lin and Huang, "Market Making with Deep Reinforcement Learning from
Limit Order Books" (IJCNN 2023, arXiv 2305.15821). The paper gives the network as a
figure and leaves several settings unstated. The authors released their code, and where
the paper is silent this project follows that code. Items below say which of the two a
choice comes from. Nothing here is an empirical result.

## Aligned

| Item | Paper / released code | Here |
| --- | --- | --- |
| Input | 10 levels x (ask price, ask size, bid price, bid size), window of 50 states (eq. 1) | same layout, `model/dataset.py` |
| State clock | one state per order-book event | one state every N book events (`--sample-events N`); see below |
| Network | released `get_lob_model`: three column-folding stages each followed by two 4x1 time convolutions, 3-branch inception to 192 channels, one multi-head attention (10 heads x 16) whose only query is the latest step, 64 outputs; LeakyReLU(0.01); no normalization layers, residuals or dropout | `model/attn_lob.py`, a layer-for-layer PyTorch port |
| Size | 176,320 parameters (Table I) | 176,320 (asserted in `tests/test_attn_lob.py`) |
| Price scaling | paper III-B2: make prices stationary, then z-score; released code: `price / mid - 1` per row with the z-score commented out | `price / mid - 1`, then a per-column z-score whose mean and deviation are fitted on the training dates only and saved with the weights; scores clipped at +-10 |
| Initial weights | Keras defaults (Glorot-uniform kernels, zero biases) | same; PyTorch's defaults shrink the signal through the stacked layers and delay learning |
| Size scaling | "max-norm"; released simulator divides each size column by its maximum in the window | same, per window, so only rows at or before the decision are used |
| Labels | eq. 5-7 as coded by the authors: mean of the next k mids against the mean of the last k, relative, k = 10, threshold 1e-5 | same; `--alpha-from-train` optionally replaces the threshold with the value that balances classes on the training dates only |
| Pre-training head | one linear layer from the 64 outputs to 3 classes | same |
| RL input | 64-number LOB state plus inventory and elapsed-time fraction | same (frozen backbone, features computed once) |
| Split | first part of the month trains, the rest tests; 20% of training for validation | whole dates: train, then validation, then test |
| Reward | dampened PnL + trading PnL - inventory penalty (eq. 12-16), eta 0.5, zeta 0.01 per squared lot | same; the closing market order at episode end is rewarded like any trade, as in the released simulator |
| Episode end | market order at the opposite best price | same (`terminal_close="touch"`) |
| Inventory cap | 10 lots, no quote on the capped side | same (`omega`) |
| `cross` fill rule | "bid higher than the lowest market ask" | strict inequality against the next decision's opposite best |

## Different on purpose

- **Decision frequency.** The paper's stocks had about 80,000 book events per stock-day
  (60-150 ms apart). The Nasdaq names here have tens of millions. Deciding on every
  event would be over a hundred times the paper's scale and far below any realistic
  reaction time, so a decision is taken every N events; N = 100 on NVDA gives a spacing
  of the same order as the paper's. A decision is never taken between messages that
  share a timestamp (see `docs/execution_model.md`).
- **Fill rule.** The released simulator fills a quote in full when a trade prints
  strictly through it and, when a trade prints exactly at it, fills with probability
  `traded / (traded + displayed size)`, a statistical stand-in for queue position. The
  `queue` rule here replaces that with the actual order-level queue; `touch` and `cross`
  are kept as the optimistic and the as-written comparisons.
- **Quotes are passive.** The paper lets a quote cross the spread and execute as a
  market order. Here quotes are tick-aligned and post-only, and by default not inside
  the displayed spread (`--inside-spread` relaxes the last part). The agent therefore
  cannot close inventory aggressively inside an episode except with D-DQN's close action.
- **Dynamic market features** (order strength, realized volatility, RSI; 24 numbers) are
  not fed to the agent. The paper's own ablation reports a small effect.
- **RL learners** are the group's earlier PyTorch C-PPO and D-DQN, not the authors'
  Tensorforce agents; the paper does not state their hyperparameters.
- **Reward in the released code** is plain PnL change minus a wide-quote penalty with
  eta = 0.9; this project follows the paper's text (hybrid reward, eta = 0.5).
- **Hours.** The paper keeps 10:00-11:30 and 13:00-14:30. Tapes here cover 09:30-16:00
  unless `--start-seconds` / `--end-seconds` narrow it.

## Optional departures for pre-training

The defaults above reproduce the paper's settings. Three switches of
`marketmaker.model.pretrain` adapt them to a US large-cap name; each run records which
were used in `pretrain_metrics.json` and in the checkpoint.

- `--alpha-from-train`. The fixed 1e-5 threshold is far below one tick of a
  100-dollar stock (about 1e-4 of the price), so almost no row is "stationary". This
  switch sets the threshold to the value that makes the three classes equally frequent
  on the training dates.
- `--price-reference window`. The released code divides each row's prices by that
  row's own mid, so the 50 rows of an input carry no information about how the mid
  moved across them, while the label compares the next k mids with the mean of the last
  k and therefore depends on that movement. With this switch every price in a window is
  expressed against the mid of the window's latest row, and the z-score is fitted on
  training windows. Nothing after the latest row is used.
- `--size-scaling log`. The max-norm divides each size column by its own largest
  value in the window; with heavy-tailed displayed sizes one large order shrinks the
  rest of the window, and the bid and ask columns get different divisors. This switch
  feeds `log(1 + size)`, z-scored per column on the training dates, so the difference
  between the bid and ask columns is the order-book imbalance.
- `--label-base last-mid`. Compares the next k mids with the current mid instead of
  the mean of the last k, so the label contains only the move after the decision.

Every pre-training run also reports two logistic regressions fitted on the training
dates (best-level size imbalance alone, and imbalance plus the mid against its last-k
mean) and the network's scores per validation and test date.

## Not decidable from the paper or the code

Optimizer, learning rate, batch size and stopping rule for pre-training; whether
Table I reports macro or weighted scores; the discrete action presets.
Pre-training here uses Adam (1e-3), batch 256, unweighted cross-entropy, and stops on
validation loss; scores are reported as accuracy and macro precision/recall/F1 with the
confusion matrix.
