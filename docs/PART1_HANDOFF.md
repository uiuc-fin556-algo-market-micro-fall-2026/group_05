# Part 1 data handoff

Part 1 produces date-scoped Parquet files for Part 2 queue simulation and Part 3
observation construction. Actual datasets remain on the approved university VM and
outside this repository. Install `pyarrow` through the `market-data` extra and set
`PRIVATE_DATASET_ROOT` to the authorized output root.

## Dataset layout and shared keys

Each completed date directory contains `mbo_events/`, `trades/`, `lob_snapshots/`,
`validation-YYYY-MM-DD.json`, and `dataset_manifest.json`. The root contains
`dataset_manifest.json`. Every table has `date`, `session_id`, `symbol`, and
`instrument_id`. `date` is the trading date; `instrument_id` is pcapmbo's daily
instrument locate and must not be joined across dates by itself. `session_id` is a
synthetic key assigned from verified ITCH start markers and capture time because
pcapmbo's normalized MBO rows do not retain the MoldUDP transport session. Scope an
order reference at least by `(date, session_id, symbol, instrument_id, order_id)`.
Order IDs are not globally unique.

All timestamps are signed integer UTC Unix-epoch nanoseconds. `ts_event_ns` is the
exchange event clock; `ts_recv_ns` is the capture/receive clock. `ts_in_delta` is the
raw pcapmbo signed `ts_recv - ts_event` delta. No separate verified policy availability
clock is present. Never convert nanoseconds through floating point. `price_1e9` is
integer nanodollars (`1e-9 USD`); `price_1e4` is the exact ITCH `1e-4 USD` value only
when divisible by 100,000, with `price_scale_compatible` indicating that condition.
Sizes are integer shares. No lot conversion is applied.

## Chronological MBO event contract (Part 2)

`mbo_events` has these fields, in file schema order:

| Field | Type / meaning |
| --- | --- |
| `date`, `session_id`, `symbol` | string date, synthetic session, symbol |
| `instrument_id` | uint32 daily pcapmbo instrument locate |
| `event_group_id` | string date/session-local normalized ITCH message group |
| `event_index` | uint64 monotonically assigned row order in the date output |
| `record_index` | uint16 row position within its `F_LAST`-terminated group |
| `sequence` | uint32 low 32 bits of Mold sequence; can wrap |
| `ts_event_ns`, `ts_recv_ns` | int64 exchange and capture/receive epoch ns |
| `publisher_id`, `channel_id` | uint16 and uint8 pcapmbo source identifiers |
| `action` | string `A`, `C`, `T`, or `F` |
| `side` | string `B`, `A`, or `N`, as supplied by pcapmbo |
| `price_1e9`, `price_1e4` | nullable int64 prices at scales above |
| `price_scale_compatible` | bool; exact conversion to `price_1e4` is available |
| `size` | uint32 shares represented by this normalized row |
| `order_id` | uint64 upstream order reference; see scoped key above |
| `flags` | uint8 pcapmbo flags; `F_LAST` closes the group, `F_MAYBE_BAD_BOOK` invalidates |
| `ts_in_delta` | int32 raw signed receive-minus-event delta in nanoseconds from pcapmbo |
| `event_semantics` | inferred group label (`displayed_execution`, `nonprintable_execution`, `order_replacement`, etc.) |
| `event_valid` | bool normalized row and resulting book state passed event checks |
| `book_valid_before`, `book_valid_after` | bool reconstruction state around the group |
| `validity_reason` | nullable string describing invalid state |
| `event_source` | string backend/version marker |

Rows are written in the pcapmbo stream order. Use `event_index`, then
`record_index`, as deterministic file-order tie breakers; timestamps and the low
32-bit sequence alone are not unique or sufficient to order rows. `event_group_id`
and `F_LAST` preserve source message grouping, including groups crossing Arrow batch
boundaries. Keep each date's events chronological and each date's book state
independent.

The normalized execution `T/F/C` group contains a trade print (`T`), informational
fill (`F`), and the resting-order reduction (`C`). The book applies `A` and `C` only;
it ignores `T` and `F` for quantity mutation. Apply the associated `C` exactly once
when updating the displayed book/queue. The separate trade tape contains `T` rows
only. Do not count `T`, `F`, and `C` as three trades or subtract execution quantity
again from the order after applying its `C`. `X` and `D` normalize to `C`; `U`
normalizes to `C` then `A`. A `C` row's size is the amount removed (for `D`, the
remaining order size). Exact `P`/`Q`/printable-`C` origin and raw trade match IDs are
not preserved; trade breaks (`B`) and correction linkage are unavailable in this
normalized output. Do not attempt correction-aware tape repair from these files.

The separate `trades` schema contains the shared keys; `trade_event_id` (string
group key); `event_index` (uint64); `sequence` (uint32); `ts_event_ns` and
`ts_recv_ns` (int64 UTC epoch ns); `price_1e9` and nullable exact `price_1e4` (int64);
`price_scale_compatible` (bool); `size` (uint32 shares); nullable `aggressor_side`
(`B`/`A` when provided); `aggressor_side_known` (bool); inferred `trade_origin`
(string); `trade_id_available` (bool, false for this backend); `flags` (uint8); and
`book_valid` (bool before processing the source group). This tape is not a correction
tape and does not include raw match IDs.

`event_valid`, `book_valid_before`, and `book_valid_after` expose invalid intervals.
`F_MAYBE_BAD_BOOK`, bad capture timestamps, unverified starts, gaps, or book lifecycle
errors invalidate reconstruction until a verified start boundary. Exclude invalid
intervals from queue episodes. In the generated reports, gap, malformed, duplicate,
unknown-order, oversized-reduction and maybe-bad-book counts are zero.

To seed a queue episode at time `T`, replay all preceding valid events from that
session's verified initialization through the chosen cutoff, retaining individual
orders and their arrival order. Apply adds and the one cancel reduction, preserve
replacements as cancel/add, and ignore informational `T/F` for displayed quantity.
An L2 snapshot alone cannot recover order IDs, priority, or queue position. If no
verified initialization precedes the episode, exact queue position cannot be seeded.

Stream batches for one instrument and session:

```python
import os
import pyarrow.dataset as ds

date = "2025-03-18"
symbol = "AAPL"
snapshot_path = os.path.join(
    os.environ["PRIVATE_DATASET_ROOT"], f"date={date}", "lob_snapshots"
)
snapshot_dataset = ds.dataset(snapshot_path, format="parquet", partitioning="hive")
session_ids = snapshot_dataset.to_table(columns=["session_id"])["session_id"].unique().to_pylist()
session = os.environ["SESSION_ID"]  # choose a value from session_ids
assert session in session_ids
path = os.path.join(os.environ["PRIVATE_DATASET_ROOT"], f"date={date}", "mbo_events")
dataset = ds.dataset(path, format="parquet", partitioning="hive")
predicate = (ds.field("symbol") == symbol) & (ds.field("session_id") == session)
event_count = 0
for batch in dataset.to_batches(filter=predicate, batch_size=100_000):
    # The single date part file is persisted in event_index/record_index order.
    for row in batch.to_pylist():
        assert row["symbol"] == symbol and row["session_id"] == session
        event_count += 1  # replace with the order-queue update for Part 2
print(f"selected MBO event rows: {event_count}")
```

The example obtains synthetic session keys from that date's comparatively small
snapshot table. The validation report's transport-session IDs are not these synthetic
keys. Do not assume a hard-coded session key is portable between dates.

## Snapshot contract (Part 3)

`lob_snapshots` fields are: shared keys above; `observation_ts_event_ns` (int64 UTC
epoch-ns cutoff); nullable `last_event_ts_event_ns`, `last_event_ts_recv_ns`, and
`last_sequence` (int64, int64, uint32); `bid_levels` and `ask_levels` (arrays of
`{price_1e9: int64, price_1e4: int64, size: uint64 shares, order_count: uint32}`);
nullable `best_bid_1e9`, `best_ask_1e9`, `spread_1e9`, and `midpoint_1e9_x2` (int64);
`total_bid_depth`, `total_ask_depth` (uint64 shares); nullable `imbalance` (float64);
`market_state`, `reconstruction_valid`, `observation_suitable`, nullable
`validity_reason`, and nullable `staleness_ns`.

Bid levels are best-to-worst (descending price); ask levels are best-to-worst
(ascending). `best_bid_1e9` and `best_ask_1e9` use the full reconstructed book, while
the arrays are limited to configured depth (10 in the completed data). Spread is ask
minus bid in nanodollars. `midpoint_1e9_x2` is bid plus ask, the exact doubled midpoint
numerator, avoiding half-nanodollar rounding. Level `size` is shares aggregated at
that price; `order_count` is the number of displayed orders. Absent levels are omitted,
not zero-price padded. Downstream tensors should mask/pad explicitly.

The UTC epoch grid is 10 seconds in this dataset. At cutoff `T`, only groups with
`ts_event_ns < T` have been applied; events timestamped exactly at `T` remain in the
future interval. `last_event_ts_event_ns` and `last_sequence` identify the latest
applied group. `observation_suitable` requires a valid, two-sided, uncrossed book;
inspect `reconstruction_valid`, `market_state`, and `validity_reason` as well. Missing
observations and invalid intervals break windows; do not interpolate across them.
The outputs do not contain an explicit regular/extended-hours label. Derive local
Eastern time from integer UTC timestamps and apply the approved exchange calendar,
including holidays and early closes, before labeling regular hours. Do not infer
actual availability time from `ts_recv_ns` without local clock-domain validation.

The 10 levels, 10-second decisions, 50-snapshot history, CNN/self-attention encoder,
192-dimensional embedding, inventory input, two normalized quoting actions, and
30-step episodes are provisional configurable team assumptions. Suggested chronological
split (not a team decision): train 2025-03-18 and 2025-03-19; validation 2025-03-21;
test 2025-04-07 and 2025-04-25. April 7 has clean reported book checks and all input
files processed, but no observed end-of-session marker; it is not verified complete
session coverage. Treat it as a stress-test observation set and do not define a
session-end-dependent episode without additional boundary evidence. Keep windows and
episodes within one date, symbol, session, valid contiguous interval, and split. Fit
normalization/preprocessing on training dates only. Subsequent executions/trades must
remain outside policy observations and may be joined only to the later execution path.

Load suitable snapshots:

```python
import os
import pyarrow.dataset as ds

date = "2025-03-18"
symbol = "AAPL"
session = os.environ["SESSION_ID"]
path = os.path.join(os.environ["PRIVATE_DATASET_ROOT"], f"date={date}", "lob_snapshots")
dataset = ds.dataset(path, format="parquet", partitioning="hive")
predicate = (
    (ds.field("symbol") == symbol)
    & (ds.field("session_id") == session)
    & ds.field("observation_suitable")
)
snapshot_count = 0
for batch in dataset.to_batches(filter=predicate, batch_size=10_000):
    for row in batch.to_pylist():
        assert row["symbol"] == symbol and row["session_id"] == session
        snapshot_count += 1  # build windows only after checking continuity/cutoffs
print(f"suitable snapshot rows: {snapshot_count}")
```

## Reproduction and interrupted runs

Install from an approved offline wheelhouse when network access is restricted:

```bash
python -m pip install --no-index --find-links /APPROVED_WHEELHOUSE \
  -e ".[dev,market-data]"
```

For a complete run, choose a new private output root. The CLI sorts each date's input
files, processes each date chronologically with independent book state, and uses
separate spawned workers by date. It refuses any selected date output directory that
already exists, in both serial and parallel modes. A failed/interrupted date is not
resumed or treated as complete; preserve it for diagnosis and use a fresh output root
for a retry. This avoids duplicate/overwritten rows. Date and root manifests are written
only after successful processing; validate each date independently.

```bash
marketmaker build-mbo --root "$AUTHORIZED_DATA_ROOT" \
  --output "$PRIVATE_OUTPUT_DIR" \
  --dates 20250318 20250319 20250321 20250407 20250425 \
  --symbols AAPL NVDA TSLA --depth 10 --sample-seconds 10 \
  --batch-size 100000 --workers 2
```

Select a subset through `--dates`; select instruments through `--symbols`; set process
concurrency through `--workers`. Keep output outside the checkout and raw capture
tree. See [aggregate validation](PART1_VALIDATION.md) for the completed run.

## Authorized teammate access

The current VM account has no visible course group membership or approved writable
shared group workspace. The university-provided student mount is read-only and the
account has no supplemental group besides the generic `nogroup`; do not change home
permissions or use a generally writable path to share data. Ask the VM/course
administrator to provide: (1) an explicitly approved group-owned writable path, (2) the group name and
authorized member list, (3) group/ACL and setgid setup with no world access, (4) quota
and backup expectations, and (5) confirmation that this dataset may be shared under
the university data-use terms. Until confirmed, teammates should generate the data
independently using the command above with their own authorized access. Never move the
data to GitHub, Drive, external storage, or an external AI service.
