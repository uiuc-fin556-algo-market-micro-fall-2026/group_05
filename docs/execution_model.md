# Execution model and model integration

Status 2026-12-19: implemented, tested on invented order flow, and since used on real
sessions (see `queue_analysis.md` and `results/final_tables.md`). This document
describes the mechanism; nothing in it is an empirical finding.

This layer answers one question: if our agent had rested a quote at a given price at a
given time, how many shares would it have received? It replaces the earlier assumption
"a print at my price means I was filled in full".

## Pipeline

```text
Part 1 mbo_events (Parquet) ─┐
                             ├► execution.build_tape ──► tape.json.gz (per symbol, per session)
replay-itch events.jsonl ────┘                            │
                              model.dataset ◄─────────────┤  observations: top-K levels per decision
                              model.env     ◄─────────────┘  execution: later order-level events
                              model.bridge ──► reference C-PPO / D-DQN / baselines
```

| Module | Needs | Role |
| --- | --- | --- |
| `marketmaker.execution.tape` | standard library | Replays one instrument order by order, writes the decision grid and the later executions/adds |
| `marketmaker.execution.mbo` | standard library; `pyarrow` to read Parquet | Turns Part 1 `mbo_events` groups back into single messages for the tape builder |
| `marketmaker.execution.queue` | standard library | Queue-aware fills for a hypothetical quote |
| `marketmaker.execution.synthetic` | standard library | Invented matching engine for tests and smoke runs |
| `marketmaker.model.dataset` | NumPy | Arrays for the model; episode and train/test boundaries |
| `marketmaker.model.env` | NumPy | Environment with three interchangeable fill rules |
| `marketmaker.model.bridge`, `.run` | PyTorch, `paper_replication` | Drives the existing learners with this environment |

The model-facing modules are not core dependencies; their tests skip when NumPy,
PyTorch or `paper_replication` are missing.

## Input contract (what this layer needs from parsing and reconstruction)

Two sources are accepted. Both end in the same tape format, so everything downstream is
unchanged.

### Part 1 Parquet dataset (`marketmaker build-mbo`, see `PART1_HANDOFF.md`)

`build_tape --mbo-root` reads `date=YYYY-MM-DD/mbo_events` for one symbol and one
session key and uses these columns: `session_id`, `symbol`, `instrument_id`,
`event_group_id`, `event_index`, `ts_event_ns`, `action`, `side`, `price_1e4`, `size`,
`order_id`, `event_valid`, `book_valid_before`, `book_valid_after`.

| Group (`action` rows) | Treated as |
| --- | --- |
| `A` | order add |
| `C` | cancel or delete: reduce the order, drop it at zero |
| `C` `A` | replace: the old order leaves, the new one joins the back of its level |
| `T` `F` `C` | execution against the resting order named by `C`, counted once |
| `F` `C` | non-printable execution: reduces the book, is **not** a fill opportunity |
| `T` | print without a book change: stored as a non-displayed print |
| anything else | unknown shape: the book fails closed |

- Row order is `event_index`; it becomes the tape sequence. Rows out of order, or more
  than one symbol / session / instrument in the stream, raise an error.
- `ts_event_ns` (UTC epoch) is converted with integer arithmetic to nanoseconds since
  Eastern midnight of the session date. The default 10-second grid then coincides with
  the Part 1 snapshot grid, and both use "events strictly before the cutoff".
- `--check-snapshots` compares every decision row with the `lob_snapshots` row at the
  same cutoff (prices and sizes, level by level). Two independently built books must
  agree. The build exits with an error and writes no tape if any row mismatches, if
  validity differs, or if nothing could be compared. The check needs a time grid: an
  event grid shares no decision times with the 10-second snapshots, so
  `--check-snapshots` is refused together with `--sample-events`. Check a 10-second
  tape of the same symbol-session instead; both grids come from the same replay.
- A stream must start at the session's first event. A queue cannot be seeded from a
  mid-session slice, so filter by symbol and session only, never by time.
- The session key is taken from `lob_snapshots` when the date has exactly one
  initialized session; otherwise pass `--session-id`.

Limits that come from the normalized format: raw match numbers, trade breaks and the
origin of a lone `T` print are not preserved. Non-printable executions are therefore
excluded by group shape rather than by match number, broken trades cannot be removed,
and non-displayed trades cannot be told apart from auction cross prints, so
`hidden_through` must stay off for tapes built from this source.

### `replay-itch` events file

One stream of normalized rows in message-sequence order, with the fields already written
to `events.jsonl`: `message_type`, `sequence`, `exchange_time_ns`, `locate`, `order_id`,
`side`, `quantity`, `price_1e4`, `match_id`, `replacement_id`, `symbol`, `system_event`,
`broken_match_id`, and the two integrity flags `event_valid` and
`book_valid_after_event`.

- Rows of other instruments are used only as a clock, so a quiet instrument still gets a
  decision row at each time boundary.
- The top-K snapshot file is not required. `build_tape --snapshots` compares our
  displayed levels against it at equal sequences as an independent cross-check.
- The trade tape is not required either: it has no resting-order reference for displayed
  executions, which is exactly the information queue position depends on.

A tape holds row-level decoded data. It is refused inside the repository and stays on
the authorized machine.

## Decision grid and causality

`--sample-seconds N` places decisions on a fixed exchange-time grid inside the session
window (default 09:30:00 to 16:00:00). `--sample-events N` places a decision after every
N-th book event of the instrument, which is how the reference paper steps. The book at
a time boundary contains events strictly before it; an event stamped exactly on the
boundary belongs to the following interval only. Observations (levels at the decision)
and execution information (events after it) are stored in separate arrays.

An event-grid decision is taken only when the exchange clock has moved past the N-th
event's timestamp. One incoming order that sweeps several price levels produces several
execution messages with one timestamp; deciding between them would let a new quote
trade against the remainder of an order that had already arrived, which inflates fills
with zero latency. The book at an event decision therefore contains every event stamped
at or before the decision time, and a burst that passes several multiples of N yields a
single decision.

## Fill rule

A quote joins the back of its price level. For a resting bid at price `p` placed after
sequence `s`, later events fill it when:

1. an execution hits a resting bid priced below `p`;
2. an execution hits a resting bid at `p` that was added after `s`, i.e. an order that
   stood behind us;
3. a sell order rests at a price at or below `p` (only possible when our bid improved
   the market; it would have traded with us instead). A later replace of that same order
   is not counted again. Switch: `crossing_adds`;
4. optionally, a non-displayed trade prints strictly below `p`. Switch: `hidden_through`,
   off by default.

Asks mirror this. Executions against orders ahead of us never fill us. Fills happen at
our price, and the quantity is capped by what historically went to lower-priority
orders. No queue length is estimated: each execution names the resting order it hit,
and that order's side, price and arrival sequence come from its own add message. No
aggressor flag is inferred anywhere in this rule.

Order-priority semantics relied on: a partial cancel keeps priority; a replace is a new
order with new priority; displayed orders match in strict price-time order.

The environment keeps a quote working while its price is unchanged (it keeps its place)
and sends it to the back when the price changes. `latency_ns` delays both the new
quote going live and the old quote's cancel; orders that arrive in between stay ahead.

With latency three things follow, and each is tested:

- The replaced quote stays live until its cancel arrives, even when that is later than
  the next decision, and anything it trades in that window is booked at its own price.
  (Until 2026-12-20 such fills were booked at the price of the new quote, which hid
  the cost of latency; every 5 ms result was re-scored after the fix.)
- The post-only check is applied when the new quote arrives, not when it was decided:
  if an opposite-side order came to rest at or through its price during the delay, the
  quote is rejected and that side has no quote until the next decision. In the INTC
  runs 1% to 3% of re-quotes are rejected this way.
- Zero-latency results do not pass through either rule.

## Imbalance-leaning baselines

The reference action space (and the authors' simulator) moves the quote centre only
against inventory: with no position the two quotes sit symmetrically around the mid,
whatever the model thinks about direction. To measure whether a directional signal is
worth money under each fill rule, every run also scores four rule-based policies,
`Lean(width, ticks)`: a fixed quoted width whose centre is shifted by
`ticks * imbalance`, with `imbalance = (bid size - ask size) / (bid size + ask size)`
at the best level of the decision row. `Lean(15%,-2t)` leans the wrong way on purpose,
as a check that a gain comes from the signal and not from quoting one-sided. They are
not learned and use nothing later than the decision row. The agents cannot use this
shift; it is a diagnostic, not part of the replication.

## Assumptions and known limits

- No market impact: historical participants do not react to our quote. The rule is exact
  until our fill would have changed what later rests in the book.
- An aggressor that exactly clears the queue ahead of us and has unpublished quantity
  left (a true immediate-or-cancel remainder) is invisible in order-level data. The rule
  gives no fill there, so it is conservative in that case.
- Non-displayed liquidity is ignored unless `hidden_through` is set.
- Auction executions are excluded. From the Parquet source they are the non-printable
  execution groups (`nonprintable_executions_excluded` in the tape summary). From the
  `replay-itch` source they are executions sharing a match number with a cross message
  (`cross_executions_excluded`), and executions later broken are excluded as well. That
  these counts are plausible must be confirmed on a real session.
- The book fails closed: an unknown order reference, an oversized execution, a row
  flagged invalid, or an upstream book-invalid flag marks every later decision invalid
  until a new start-of-messages event. Invalid rows are never used in an episode.
- Rows with fewer than K displayed levels on either side are treated as invalid for the
  model.

## Verification done

Synthetic only. The matching engine in `execution.synthetic` replays one random order
flow twice: once as "history", and once with our quote really resting in the book as an
unpublished order. The fills from the rule above equal the fills of that real resting
order, interval by interval, across 30 seeds, both sides, at the touch and one tick
inside. Deliberately breaking the priority comparison, the through-price rule or the
replace handling makes those tests fail.

The Parquet adapter is checked the same way: one synthetic flow is encoded both as
`replay-itch` rows and as Part 1 groups, and the two tapes and the fills computed from
them are identical. Decision-row levels also equal snapshots produced by the Part 1
`MboBook` class on the same rows. No real Parquet file has been read yet.

## Environment

`L3MarketMakingEnv` keeps the reference action space (two actions in [0, 1]: bias against
inventory, quoted width) and reward (dampened mark-to-market change plus spread capture
minus a quadratic inventory penalty), and the same `reset` / `step` / `obs` surface as
the earlier `QuoteThroughEnv`, so the existing training loops drive it unchanged.

| `fill_mode` | Rule | Purpose |
| --- | --- | --- |
| `queue` | order-level priority, partial fills in shares | the new, realistic assumption |
| `touch` | full fill when a later execution prints at or through the quote on its side | the earlier crypto rule |
| `cross` | full fill when the next decision's opposite best is strictly through the quote | the rule as the paper states it |

`run_experiment` trains the agents once and scores every policy under all three rules on
the same held-out episodes, so the gap between rules is the effect of the execution
assumption alone.

Differences from the earlier crypto environment, all configurable in `L3EnvConfig`:

| Item | Earlier | Here |
| --- | --- | --- |
| Price units | float USD | integer 1e-4 USD in the tape, float USD at the model boundary |
| Quote prices | continuous | snapped to the tick (bid down, ask up), post-only |
| Size | 0.001 BTC per fill | `trade_unit` shares, partial fills possible |
| Episode end | flatten at mid | flatten at the touch by default (`terminal_close`); the closing trade's cost is part of the last reward |
| Sessions | one continuous series | windows and episodes never span two sessions |
| Split | 80/20 by row | whole trading dates: train, then validation, then test (`--val-dates`, `--test-dates`); all symbols of a date stay together |
| Backbone | 192 features, fitted on crypto | paper-aligned Attn-LOB, 64 features, pre-trained on the training dates ([model_alignment.md](model_alignment.md)) |
| Fees | none | `maker_rebate`, `taker_fee` per share, default 0 |

`max_bias`, `max_spread`, `zeta`, `reward_scale`, `trade_unit` and `omega` are provisional
settings, not calibrated constants. The inventory penalty is in trade units while PnL is
in USD, so `reward_scale` or `zeta` must be revisited once an instrument is chosen.

## Commands

```bash
python -m marketmaker.execution.build_tape --mbo-root "$PRIVATE_DATASET_ROOT" \
    --symbol SYMBOL --session YYYYMMDD --check-snapshots \
    --output OUTSIDE_REPO/tapes/SYMBOL_YYYYMMDD.json.gz

python -m marketmaker.execution.build_tape --events RUN/events.jsonl --symbol SYMBOL \
    --session YYYYMMDD --output OUTSIDE_REPO/tapes/SYMBOL_YYYYMMDD.json.gz \
    --snapshots RUN/snapshots.jsonl

python -m marketmaker.execution.build_tape --mbo-root "$PRIVATE_DATASET_ROOT" \
    --symbol SYMBOL --session YYYYMMDD --sample-events 100 \
    --output OUTSIDE_REPO/tapes_ev100/SYMBOL_YYYYMMDD.json.gz

python -m marketmaker.model.pretrain --tapes OUTSIDE_REPO/tapes_ev100 \
    --out OUTSIDE_REPO/pretrain --val-dates 20250321 --test-dates 20250407 20250425

python -m marketmaker.model.run --tapes OUTSIDE_REPO/tapes_ev100 --out OUTSIDE_REPO/run1 \
    --checkpoint OUTSIDE_REPO/pretrain/attn_lob.pt \
    --val-dates 20250321 --test-dates 20250407 20250425 --episode-len 2000

DATA="$PRIVATE_DATASET_ROOT" RUNS=OUTSIDE_REPO scripts/run_event_experiment.sh   # all of the above

python -m marketmaker.model.run --synthetic --out OUTSIDE_REPO/smoke   # no market data
```

A run without `--checkpoint` uses a randomly initialised backbone and only proves the
pipeline runs.

## Open items

- Build one real symbol-session from the Part 1 dataset and review the tape summary and
  the snapshot cross-check (`mismatched` and `validity_differs` must both be zero).
- The Part 1 dataset samples every 10 seconds. The reference paper decides on every
  order-book event; `--sample-seconds` / `--sample-events` rebuild the tape at a finer
  step from the same `mbo_events` without rerunning Part 1.
- Run `marketmaker.model.pretrain` on real tapes and review class shares and test
  scores before using the backbone; the earlier crypto checkpoint must not be used for
  conclusions here.
- Choose instruments, sessions and decision frequency; tight one-tick-spread names make
  queue position matter most.
- Full-session scale: a symbol-day in the Part 1 dataset is 4 to 48 million rows, read
  and replayed in pure Python. Time one symbol-day before planning the full run.
- Agree in the group whether the `touch` rule's use of the resting side is acceptable as
  a comparison baseline. The `queue` rule does not depend on it.
