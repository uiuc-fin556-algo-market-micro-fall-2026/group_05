"""Order-level replay of one instrument into a compact fill tape.

Input is the stream of normalized ITCH rows produced by ``marketmaker replay-itch``
(the ``events.jsonl`` row schema). Output is a :class:`DayTape`: a decision grid with
the top-of-book levels visible at each decision point, plus the later order-level
events a hypothetical resting quote could have interacted with. The grid rows are the
observation path; the execution and add arrays are the withheld future-execution path.

Semantics relied on (ITCH 5.0, as decoded in ``marketmaker.data``):

- A/F add a displayed order at the back of its price level.
- E/C execute against the referenced *resting* order. The resting order's side and
  limit price come from its own add message, never from an inferred flag.
- X reduces an order and keeps its queue priority; D removes it.
- U removes the old order and adds the replacement as a new order, so the replacement
  takes a new (later) queue priority.
- P is a trade against a non-displayed order; it never changes the displayed book.

All prices are integer 1e-4 USD and all times are integer nanoseconds since midnight in
the exchange clock. Nothing here infers an aggressor flag; the side stored with an
execution is the resting order's side.
"""

from __future__ import annotations

import gzip
import heapq
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

BID = 1
ASK = -1
FORMAT = "marketmaker-fill-tape-v1"
NS_PER_SECOND = 1_000_000_000
REGULAR_OPEN_NS = (9 * 3600 + 30 * 60) * NS_PER_SECOND
REGULAR_CLOSE_NS = 16 * 3600 * NS_PER_SECOND

_BOOK_KINDS = frozenset("AFECXDU")
_SIDES = {"B": BID, "S": ASK}


class TapeError(ValueError):
    """Invalid grid specification or unreadable tape file."""


@dataclass(frozen=True)
class GridSpec:
    """Decision grid: either fixed exchange-time steps or every N instrument events.

    ``interval_ns`` places a decision at ``start_ns + k * interval_ns``; the state at a
    boundary contains events strictly before it, so an event stamped exactly on a
    boundary is execution information for the following interval only. ``every_events``
    places a decision after every N-th book event of the instrument inside the window,
    which mirrors event-driven decision making. Such a decision is taken only once the
    exchange clock has moved past that event's timestamp: one incoming order can produce
    several messages with one timestamp (a sweep through several price levels), and a
    decision in the middle of them would let a new quote trade against the rest of an
    order that had already arrived. The state at an event decision therefore contains
    every event stamped at or before the decision time.
    """

    interval_ns: int | None = 10 * NS_PER_SECOND
    every_events: int | None = None
    start_ns: int = REGULAR_OPEN_NS
    end_ns: int = REGULAR_CLOSE_NS

    def __post_init__(self) -> None:
        if (self.interval_ns is None) == (self.every_events is None):
            raise TapeError("set exactly one of interval_ns and every_events")
        step = self.interval_ns if self.interval_ns is not None else self.every_events
        if type(step) is not int or step < 1:
            raise TapeError("grid step must be a positive integer")
        if not 0 <= self.start_ns < self.end_ns:
            raise TapeError("grid window must satisfy 0 <= start_ns < end_ns")


@dataclass
class DayTape:
    """One instrument, one session: decision grid plus later order-level events.

    ``exec_side``/``add_side`` use ``BID`` (+1) and ``ASK`` (-1). Level arrays are
    flattened ``rows * depth`` with 0 marking a missing level. ``grid_*_lo[i]`` is the
    index of the first execution/add/hidden-trade row that happens after decision ``i``;
    the interval of decision ``i`` ends where decision ``i + 1`` begins.
    """

    symbol: str
    session: str
    depth: int
    grid: dict[str, int | None]
    meta: dict[str, object] = field(default_factory=dict)
    grid_seq: list[int] = field(default_factory=list)
    grid_time_ns: list[int] = field(default_factory=list)
    grid_valid: list[int] = field(default_factory=list)
    grid_exec_lo: list[int] = field(default_factory=list)
    grid_add_lo: list[int] = field(default_factory=list)
    grid_hidden_lo: list[int] = field(default_factory=list)
    bid_price: list[int] = field(default_factory=list)
    bid_size: list[int] = field(default_factory=list)
    ask_price: list[int] = field(default_factory=list)
    ask_size: list[int] = field(default_factory=list)
    exec_seq: list[int] = field(default_factory=list)
    exec_time_ns: list[int] = field(default_factory=list)
    exec_side: list[int] = field(default_factory=list)
    exec_price: list[int] = field(default_factory=list)
    exec_trade_price: list[int] = field(default_factory=list)
    exec_qty: list[int] = field(default_factory=list)
    exec_order_seq: list[int] = field(default_factory=list)
    add_seq: list[int] = field(default_factory=list)
    add_time_ns: list[int] = field(default_factory=list)
    add_side: list[int] = field(default_factory=list)
    add_price: list[int] = field(default_factory=list)
    add_qty: list[int] = field(default_factory=list)
    add_order_id: list[int] = field(default_factory=list)
    add_replaces: list[int] = field(default_factory=list)  # 0 when not a replace
    hidden_seq: list[int] = field(default_factory=list)
    hidden_time_ns: list[int] = field(default_factory=list)
    hidden_price: list[int] = field(default_factory=list)
    hidden_qty: list[int] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        return len(self.grid_seq)

    def levels(self, row: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Displayed (price, size) levels at decision ``row``, best first."""
        lo, hi = row * self.depth, (row + 1) * self.depth
        bids = [
            (p, q) for p, q in zip(self.bid_price[lo:hi], self.bid_size[lo:hi], strict=True) if p
        ]
        asks = [
            (p, q) for p, q in zip(self.ask_price[lo:hi], self.ask_size[lo:hi], strict=True) if p
        ]
        return bids, asks

    def span(self, lo_index: list[int], total: int, row: int) -> tuple[int, int]:
        """Half-open index range of the events inside the interval after ``row``."""
        hi = lo_index[row + 1] if row + 1 < len(lo_index) else total
        return lo_index[row], hi

    def save(self, path: Path) -> None:
        """Write a gzip JSON file. Row-level content: keep it outside the repository.

        The arrays are written as they are (``asdict`` would deep-copy every list
        first), at zlib's default level 6: about four times faster than level 9 on a
        real symbol-day, for a file about 1% larger. The file format is unchanged.
        """
        payload = {"format": FORMAT, **{f.name: getattr(self, f.name) for f in fields(self)}}
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as handle:
            json.dump(payload, handle, separators=(",", ":"))

    @classmethod
    def load(cls, path: Path) -> DayTape:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or payload.pop("format", None) != FORMAT:
            raise TapeError("not a marketmaker fill tape")
        try:
            return cls(**payload)
        except TypeError as exc:
            raise TapeError("fill tape has unexpected fields") from exc


class TapeBuilder:
    """Streaming builder. Feed every normalized row in sequence order, then finish.

    Rows of other instruments are needed only for their clock: a quiet instrument still
    gets a grid row at each time boundary because the feed's clock moved on. The book
    fails closed: an unknown order reference, an over-sized execution, a row flagged
    invalid upstream, or an upstream book-invalid flag marks every later grid row
    invalid until a new start-of-messages event.
    """

    def __init__(
        self,
        symbol: str,
        session: str,
        grid: GridSpec | None = None,
        *,
        depth: int = 10,
        locate: int | None = None,
    ) -> None:
        if type(depth) is not int or depth < 1:
            raise TapeError("depth must be a positive integer")
        self.symbol = symbol
        self.grid = grid or GridSpec()
        self.locate = locate
        self.tape = DayTape(symbol, session, depth, asdict(self.grid))
        self.orders: dict[int, list[int]] = {}  # id -> [side, price, remaining, add_seq]
        self.bids: dict[int, int] = {}
        self.asks: dict[int, int] = {}
        self.book_valid = False
        self.last_seq = -1
        self.last_time_ns = -1
        self.anomalies = 0
        self.instrument_events = 0
        self._window_events = 0
        self._pending_event_ns: int | None = None
        self._next_boundary: int | None = (
            self.grid.start_ns if self.grid.interval_ns is not None else None
        )
        self._exec_match: list[int | None] = []
        self._void_matches: set[int] = set()
        self._cross_matches: set[int] = set()

    # -- public -----------------------------------------------------------------
    def feed(self, row: Mapping[str, object]) -> None:
        kind = row.get("message_type")
        seq = row.get("sequence")
        time_ns = row.get("exchange_time_ns")
        if type(seq) is not int:
            raise TapeError("row without an integer sequence")
        if type(time_ns) is int and time_ns >= 0:
            if self._pending_event_ns is not None and time_ns > self._pending_event_ns:
                self._flush_event_decision()
            self._advance_clock(time_ns)
            self.last_time_ns = time_ns
        try:
            self._apply(row, kind, seq, time_ns if type(time_ns) is int else None)
        finally:
            self.last_seq = seq

    def feed_all(self, rows: Iterable[Mapping[str, object]]) -> TapeBuilder:
        for row in rows:
            self.feed(row)
        return self

    def finish(self) -> DayTape:
        self._flush_event_decision()
        tape = self.tape
        voided = 0
        cross = 0
        for index, match in enumerate(self._exec_match):
            if match is None or not tape.exec_qty[index]:
                continue
            if match in self._cross_matches:
                tape.exec_qty[index] = 0
                cross += 1
            elif match in self._void_matches:
                tape.exec_qty[index] = 0
                voided += 1
        tape.meta = {
            "locate": self.locate,
            "grid_rows": tape.n_rows,
            "valid_grid_rows": sum(tape.grid_valid),
            "executions": len(tape.exec_seq),
            "cross_executions_excluded": cross,
            "broken_executions_excluded": voided,
            "adds": len(tape.add_seq),
            "hidden_trades": len(tape.hidden_seq),
            "instrument_events": self.instrument_events,
            "book_anomalies": self.anomalies,
            "book_valid_at_end": self.book_valid,
            "last_sequence": self.last_seq,
            "last_exchange_time_ns": self.last_time_ns,
            "open_orders_at_end": len(self.orders),
        }
        return tape

    def top(self, depth: int | None = None) -> tuple[list[list[int]], list[list[int]]]:
        """Current displayed levels as ``[[price, size], ...]``, best first."""
        k = depth or self.tape.depth
        bids = [[p, self.bids[p]] for p in heapq.nlargest(k, self.bids)]
        asks = [[p, self.asks[p]] for p in heapq.nsmallest(k, self.asks)]
        return bids, asks

    # -- internals --------------------------------------------------------------
    def _advance_clock(self, time_ns: int) -> None:
        step = self.grid.interval_ns
        while self._next_boundary is not None and time_ns >= self._next_boundary:
            self._emit(self._next_boundary, self.last_seq)
            nxt = self._next_boundary + (step or 0)
            self._next_boundary = nxt if nxt <= self.grid.end_ns else None

    def _flush_event_decision(self) -> None:
        """Emit the event-grid decision that was waiting for its timestamp to end."""
        if self._pending_event_ns is not None:
            self._emit(self._pending_event_ns, self.last_seq)
            self._pending_event_ns = None

    def _emit(self, time_ns: int, seq: int) -> None:
        tape = self.tape
        bids, asks = self.top()
        valid = self.book_valid and bool(bids) and bool(asks) and bids[0][0] < asks[0][0]
        tape.grid_seq.append(seq)
        tape.grid_time_ns.append(time_ns)
        tape.grid_valid.append(int(valid))
        tape.grid_exec_lo.append(len(tape.exec_seq))
        tape.grid_add_lo.append(len(tape.add_seq))
        tape.grid_hidden_lo.append(len(tape.hidden_seq))
        pad = [[0, 0]] * tape.depth
        for levels, prices, sizes in (
            (bids, tape.bid_price, tape.bid_size),
            (asks, tape.ask_price, tape.ask_size),
        ):
            for price, size in (levels + pad)[: tape.depth]:
                prices.append(price)
                sizes.append(size)

    def _recording(self, time_ns: int | None) -> bool:
        return bool(self.tape.grid_seq) and time_ns is not None and time_ns < self.grid.end_ns

    def _fail(self) -> None:
        self.anomalies += 1
        self.book_valid = False

    def _level(self, side: int, price: int, delta: int) -> None:
        levels = self.bids if side == BID else self.asks
        size = levels.get(price, 0) + delta
        if size > 0:
            levels[price] = size
        else:
            levels.pop(price, None)

    def _add(
        self,
        order_id: int,
        side: int,
        price: int,
        qty: int,
        seq: int,
        t: int | None,
        replaces: int = 0,
    ) -> None:
        self.orders[order_id] = [side, price, qty, seq]
        self._level(side, price, qty)
        if self._recording(t):
            tape = self.tape
            tape.add_seq.append(seq)
            tape.add_time_ns.append(t or 0)
            tape.add_side.append(side)
            tape.add_price.append(price)
            tape.add_qty.append(qty)
            tape.add_order_id.append(order_id)
            tape.add_replaces.append(replaces)

    def _apply(self, row: Mapping[str, object], kind: object, seq: int, t: int | None) -> None:
        if kind == "S":
            if row.get("system_event") == "O":
                self.orders.clear()
                self.bids.clear()
                self.asks.clear()
                self.book_valid = row.get("book_valid_after_event", True) is not False
            return
        if row.get("book_valid_after_event") is False:
            # Upstream lost the feed (gap, reversal, malformed message): our copy of this
            # instrument can no longer be trusted either.
            self.book_valid = False
        if kind == "R":
            if row.get("symbol") == self.symbol and type(row.get("locate")) is int:
                self.locate = row["locate"]  # type: ignore[assignment]
            return
        if self.locate is None or row.get("locate") != self.locate:
            return
        if kind == "Q":
            if type(row.get("match_id")) is int:
                self._cross_matches.add(row["match_id"])  # type: ignore[arg-type]
            return
        if kind == "B":
            if type(row.get("broken_match_id")) is int:
                self._void_matches.add(row["broken_match_id"])  # type: ignore[arg-type]
            return
        qty = row.get("quantity")
        price = row.get("price_1e4")
        order_id = row.get("order_id")
        if kind == "P":
            if self._recording(t) and type(price) is int and type(qty) is int and qty > 0:
                tape = self.tape
                tape.hidden_seq.append(seq)
                tape.hidden_time_ns.append(t or 0)
                tape.hidden_price.append(price)
                tape.hidden_qty.append(qty)
            return
        if kind not in _BOOK_KINDS:
            return
        self.instrument_events += 1
        if row.get("event_valid") is False or type(order_id) is not int:
            self._fail()
            return
        if kind in ("A", "F"):
            side = _SIDES.get(row.get("side"))  # type: ignore[arg-type]
            if (
                side is None
                or type(price) is not int
                or type(qty) is not int
                or qty <= 0
                or order_id in self.orders
            ):
                self._fail()
                return
            self._add(order_id, side, price, qty, seq, t)
        elif kind == "U":
            old = self.orders.pop(row.get("replacement_id"), None)  # type: ignore[arg-type]
            if (
                old is None
                or type(price) is not int
                or type(qty) is not int
                or qty <= 0
                or order_id in self.orders
            ):
                if old is not None:
                    self._level(old[0], old[1], -old[2])
                self._fail()
                return
            self._level(old[0], old[1], -old[2])
            replaced = row.get("replacement_id")
            self._add(
                order_id, old[0], price, qty, seq, t, replaced if type(replaced) is int else 0
            )
        else:
            order = self.orders.get(order_id)
            if order is None:
                self._fail()
                return
            if kind == "D":
                self._level(order[0], order[1], -order[2])
                del self.orders[order_id]
            else:
                if type(qty) is not int or qty <= 0 or qty > order[2]:
                    self._fail()
                    return
                if kind in ("E", "C") and self._recording(t):
                    tape = self.tape
                    tape.exec_seq.append(seq)
                    tape.exec_time_ns.append(t or 0)
                    tape.exec_side.append(order[0])
                    tape.exec_price.append(order[1])
                    tape.exec_trade_price.append(price if type(price) is int else order[1])
                    tape.exec_qty.append(qty)
                    tape.exec_order_seq.append(order[3])
                    match = row.get("match_id")
                    self._exec_match.append(match if type(match) is int else None)
                self._level(order[0], order[1], -qty)
                order[2] -= qty
                if order[2] == 0:
                    del self.orders[order_id]
        if (
            self.grid.every_events is not None
            and t is not None
            and self.grid.start_ns <= t < self.grid.end_ns
        ):
            self._window_events += 1
            if self._window_events % self.grid.every_events == 0:
                # Decide once this timestamp is over (see GridSpec); a burst that
                # passes several multiples of N still yields one decision.
                self._pending_event_ns = t
