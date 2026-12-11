# Queue analysis on the Part 1 dataset

Owner: Ching-Hao Chang (cc202). Builds on the execution layer in
[`execution_model.md`](execution_model.md) (ChiaChun Hsu). This document covers two
things: making tape building fit the shared VM, and measuring what the queue fill rule
does on real sessions compared with the `touch` and `cross` rules.

Everything reported here is an aggregate. Tapes and row-level data stay on the
authorized machine, outside the repository.

## 1. Tape building: memory and time

The first real run (AAPL, 2025-04-25, 4.4M `mbo_events` rows) took 2 min 08 s and
peaked at 5.1 GB. Measured by phase:

| Phase | Time | Peak RSS |
| --- | --- | --- |
| Read the symbol's rows only | 8 s | 4.45 GB |
| + build the tape | 37 s | 5.03 GB |
| + save (gzip level 9) | 127 s | 5.19 GB |

Two causes, two changes:

- **Reading.** `Dataset.to_batches(filter=...)` reads ahead and decodes many row
  groups of the whole date file at once; the three symbols are interleaved in every row
  group, so the filter cannot skip any. `mbo._iter` now reads one row group at a time
  with `ParquetFile.iter_batches` and filters in Arrow. Peak for reading drops to
  0.54 GB on that day and 1.38 GB on the largest one (NVDA 2025-04-07, 47.5M rows).
- **Saving.** `DayTape.save` deep-copied every array through `dataclasses.asdict` and
  compressed at gzip level 9. It now writes the arrays in place at level 6: 18 s
  instead of 72 s on the same tape, for a file 1% larger. The format is unchanged and
  old tapes still load.

After the change, the same AAPL build takes 1 min 04 s and peaks at 1.1 GB, and the
tape is field-for-field identical to the one built before the change. The snapshot
cross-check still reports 0 mismatches.

All 15 symbol-days were then built with `--check-snapshots`, three at a time. Each took
1 to 4.5 minutes at 1.2 to 3.5 GB, except NVDA 2025-04-07 (970k executions): 10 min,
6.2 GB, now dominated by the tape itself rather than by reading. Every symbol-day
compared 2,341 of 2,341 decision rows with `lob_snapshots`: 0 mismatched, 0
`validity_differs`, 0 book anomalies, book valid at the end of the session.

## 2. Experiment

A fixed, policy-free experiment, so the effect of the fill rule is not mixed with what
a policy learned. `python -m marketmaker.execution.queue_analysis`:

- At every 10-second decision row whose book stays valid for the next 30 rows
  (5 minutes), place a 100-share bid at the best bid and a 100-share ask at the best
  ask. Each joins the back of its price level and rests unchanged.
- Score the same placements under the three rules of `L3MarketMakingEnv`:
  - `queue`: `QueueFillModel` (price-time priority, partial fills in shares);
  - `touch`: full fill in the first interval in which a displayed execution against
    the quote's side prints at or through the quote;
  - `cross`: full fill in the first interval after which the next row's opposite best
    price has reached the quote.

Measured per symbol-day, then pooled per symbol weighted by the number of placements:

| Metric | Definition |
| --- | --- |
| Fill probability | Share of placements with any fill within 10 s, 30 s, 1 min, 5 min. For `queue` also the share fully filled. |
| Queue ahead | Displayed shares already at the quote price when placed. Fill probability within 1 min by quintile. |
| Markout | For placements first filled in their first interval: `mid - bid` (bid) or `ask - mid` (ask), in cents per share, at 0 s, 1 min, 5 min after that interval ends. Positive means the fill was worth more than its price. `all_placements` is the same quantity over every placement; pooled over both sides the drift cancels and it equals the mean half spread, the value of a fill with no adverse selection. |
| Latency | Queue-rule fill probability within 10 s and 1 min when the quote goes live 0, 0.1, 1, 10, 100 or 1000 ms after the decision; orders added in between keep priority. |

## 3. Assumptions and limits

- Everything in the queue rule's own list applies: no market impact, historical
  cancels unchanged, strict price-time priority on displayed orders.
- The book is Nasdaq TotalView only, including odd lots. Best levels are often odd-lot
  orders and spreads are wider than the consolidated NBBO. Results describe quoting on
  Nasdaq alone.
- Fill times are known only to the 10-second interval. The `0s` markout is taken at the
  end of the fill interval, up to 10 s after the fill.
- Placements every 10 s overlap in time (each rests up to 5 minutes), so they are not
  independent observations. No confidence intervals are claimed from their count.
- Quotes join the touch and never improve the price, so `crossing_adds` rarely matters
  here; `hidden_through` stays off as required for Parquet-built tapes.
- `touch` and `cross` are scored over the same horizons for comparison; inside the
  environment they are applied one interval at a time.

## 4. Reproduce

```bash
# Tapes for every symbol-day (outside the repository)
python -m marketmaker.execution.build_tape --mbo-root "$PRIVATE_DATASET_ROOT" \
    --symbol SYMBOL --session YYYYMMDD --check-snapshots --output TAPES/SYMBOL_YYYYMMDD.json.gz

# Aggregates, then figures and tables (matplotlib needed for the second step only)
python -m marketmaker.execution.queue_analysis --tapes TAPES --output stats.json
python scripts/plot_queue_analysis.py --stats stats.json --out FIGURES
```

## 5. Results

Full run: 15 symbol-days, 4,622 placements each (2,311 rows x 2 sides), 7 minutes.
Days pooled per symbol; per-day numbers are in the generated `summary.md`.

**Fill probability.**

| Symbol | Rule | 10 s | 1 min | 5 min |
| --- | --- | ---: | ---: | ---: |
| AAPL | queue (any / full) | 73.2% / 69.8% | 89.2% / 87.7% | 95.1% / 94.4% |
| AAPL | touch | 74.7% | 89.7% | 95.3% |
| AAPL | cross | 37.1% | 69.2% | 85.3% |
| NVDA | queue (any / full) | 85.0% / 83.7% | 94.1% / 93.5% | 97.4% / 97.2% |
| NVDA | touch | 84.4% | 93.8% | 97.4% |
| NVDA | cross | 44.1% | 74.1% | 88.2% |
| TSLA | queue (any / full) | 75.7% / 71.1% | 90.4% / 88.4% | 95.9% / 95.0% |
| TSLA | touch | 78.2% | 91.2% | 96.3% |
| TSLA | cross | 33.4% | 66.4% | 84.5% |

**Markouts, cents per share** (first-interval fills; midpoint 1 minute after the fill
interval, minus the quote price):

| Symbol | Half spread (all placements) | queue | touch | cross |
| --- | ---: | ---: | ---: | ---: |
| AAPL | +1.62 | −0.94 | −0.72 | −8.15 |
| NVDA | +0.75 | −0.42 | −0.46 | −6.36 |
| TSLA | +4.55 | −1.69 | −0.91 | −20.44 |

**Latency.** Queue-rule fill probability within 10 s does not change up to 10 ms, drops
by at most 0.8 points at 100 ms and by 3.8 to 5.6 points at 1 s.

**Queue ahead.** Fill probability within 1 minute falls only from the shortest to the
longest quintile of displayed size ahead: AAPL 91.8% → 87.3%, NVDA 95.8% → 92.3%,
TSLA 93.0% → 89.5%. Median displayed size ahead per day: AAPL 100 to 180 shares, NVDA
315 to 440, TSLA 110 to 126.

**What this says.**

1. At a 10-second decision step, queue position changes little: the queue rule fills
   within 2.5 points of the touch rule at every horizon. The best levels are thin
   (often odd-lot orders on Nasdaq) and turn over fast, so by the end of an interval a
   print at our price has usually reached orders behind us or traded through the level.
   On some NVDA days queue fills slightly more often than touch: the level empties by
   cancels and a sell order then rests at our price, a fill with no print.
2. The fills the queue rule takes away are the benign ones. For AAPL and TSLA, queue
   fills are worse than touch fills (−0.94 vs −0.72 and −1.69 vs −0.91 cents), because
   touch also counts prints that only hit orders ahead of us, after which the price
   often holds. Touch therefore overstates the quality of fills more than their number.
3. The `cross` rule halves the fill rate at 10 s, and the fills it keeps are the most
   toxic (−6 to −20 cents): it only fills when the market moves through the quote.
   A policy trained under `cross` sees far fewer and far worse fills than a queued
   order would get.
4. Under every rule, fills at the touch lose against the midpoint one minute later by
   more than the half spread they capture. On average per fill, joining the touch every
   10 seconds loses money before fees and rebates; a profitable policy has to avoid adverse selection
   (skew, widen or step back), which is the job of the price-direction model.
5. Recommendation for the environment: train and evaluate with `queue`; report `touch`
   and `cross` as sensitivity cases, not as alternatives of equal standing.

## 6. Open items

- **Spreads are wide on Nasdaq alone.** Share of rows with a one-tick spread on the four
  ordinary days: NVDA 66 to 84%, AAPL 14 to 24%, TSLA under 1% (mean 5.7 to 7.0 ticks).
  On 2025-04-07 all three widen (AAPL 0.6%, NVDA 12.8%; TSLA mean 18.9 ticks). This may
  be real (Nasdaq book only, volatile period, high-priced names) but it should be
  checked: run the reference `replay-itch` decoder on one symbol-hour and compare the
  book with the pcapmbo-built tape. If pcapmbo dropped a class of adds together with
  all later messages for those orders, no unknown-order reference would show up, and
  both Part 1 and the tape would agree with each other while missing liquidity.
- **Opening cross.** Printable executions of the 09:30 opening cross land in the first
  interval and can fill placements at row 0 only. Excluding them would change one row
  in 2,341 per day.
- **Auction exclusions.** `nonprintable_executions_excluded` is 0 on NVDA and TSLA
  2025-03-19 and between 4 and 189 elsewhere; whether that pattern is plausible is still
  open (also listed in `execution_model.md`).
- **Finer steps.** At 10 s queue position barely matters. Rebuilding tapes with
  `--sample-events` (decisions every N events, as in the reference paper) would show
  whether it matters at the time scale the model actually trades on.
