"""Queue-aware fills for a hypothetical resting quote, from order-level history.

A quote placed at decision time joins the back of its price level. Under price-time
priority it trades only after everything that had priority over it. With order-level
data that does not need an estimated queue length: every historical execution names the
resting order it hit, so a later execution proves our turn had come when the order it
hit had *lower* priority than ours.

A resting bid at price ``p`` with priority sequence ``s`` is filled by:

1. an execution against a resting bid priced below ``p`` (the seller would have reached
   our better-priced bid first);
2. an execution against a resting bid at ``p`` that was added after ``s`` (it stood
   behind us in the queue);
3. optionally, a sell order that rested at a price at or below ``p``. That can only
   happen when our bid improved the market, and such an order would have traded with us
   instead of resting (a later replace of that same order is not counted again);
4. optionally, a non-displayed trade strictly below ``p``.

Asks mirror this. Executions against orders that stood ahead of us never fill us; they
are what consumes the queue in front. Fills happen at our own quote price. The fill
quantity is capped by the historical quantity that went to lower-priority orders, so no
liquidity is invented.

Assumptions (state them next to any result): historical order flow does not react to
our quote (no market impact), other participants' cancels are unchanged, and the venue
matches displayed orders in strict price-time order.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field

from marketmaker.execution.tape import ASK, BID, DayTape


@dataclass
class Quote:
    side: int
    price: int
    remaining: int
    priority_seq: int  # resting orders added after this sequence are behind us
    active_ns: int  # first exchange time at which the quote can trade
    placed_row: int
    queue_ahead: int | None  # displayed shares already at our price when we decided
    # Opposite-side orders that would have traded with us instead of resting. A later
    # replace of one of them is the same liquidity, not new liquidity.
    consumed: set[int] = field(default_factory=set)
    # Shares of the most recent ``advance`` call by what filled them: executions
    # "through" our price, executions "behind" us at our price, "crossing" orders that
    # rested at or through our price, and "hidden" trades through it.
    last_fill: dict[str, int] = field(default_factory=dict)
    # True when the venue refused the quote on arrival (see ``post_only_on_arrival``).
    rejected: bool = False


class QueueFillModel:
    """Fill model over one :class:`DayTape`.

    ``latency_ns`` delays the moment a new quote becomes live (and, symmetrically, the
    moment the quote it replaces stops being live); orders added during that delay keep
    priority over us.

    ``post_only_on_arrival`` applies the post-only check when the quote reaches the
    venue instead of when it was decided: if an opposite-side order came to rest at or
    through our price during the delay, the quote would lock or cross the market on
    arrival and is rejected (it never becomes live). Without it such a quote would be
    filled at its own stale price, worse than the market, which overstates the cost of
    latency. It has no effect at zero latency.
    """

    def __init__(
        self,
        tape: DayTape,
        *,
        latency_ns: int = 0,
        crossing_adds: bool = True,
        hidden_through: bool = False,
        post_only_on_arrival: bool = False,
    ) -> None:
        if type(latency_ns) is not int or latency_ns < 0:
            raise ValueError("latency_ns must be a nonnegative integer")
        self.tape = tape
        self.latency_ns = latency_ns
        self.crossing_adds = crossing_adds
        self.hidden_through = hidden_through
        self.post_only_on_arrival = post_only_on_arrival
        rows = tape.n_rows
        # Per-interval extremes let the common "nothing came near our price" step
        # return without scanning the interval.
        self._bid_exec_min: list[int | None] = [None] * rows
        self._ask_exec_max: list[int | None] = [None] * rows
        self._ask_add_min: list[int | None] = [None] * rows
        self._bid_add_max: list[int | None] = [None] * rows
        self._hidden_min: list[int | None] = [None] * rows
        self._hidden_max: list[int | None] = [None] * rows
        for row in range(rows):
            lo, hi = tape.span(tape.grid_exec_lo, len(tape.exec_seq), row)
            bid_prices = [
                tape.exec_price[i]
                for i in range(lo, hi)
                if tape.exec_qty[i] and tape.exec_side[i] == BID
            ]
            ask_prices = [
                tape.exec_price[i]
                for i in range(lo, hi)
                if tape.exec_qty[i] and tape.exec_side[i] == ASK
            ]
            self._bid_exec_min[row] = min(bid_prices) if bid_prices else None
            self._ask_exec_max[row] = max(ask_prices) if ask_prices else None
            lo, hi = tape.span(tape.grid_add_lo, len(tape.add_seq), row)
            ask_adds = [tape.add_price[i] for i in range(lo, hi) if tape.add_side[i] == ASK]
            bid_adds = [tape.add_price[i] for i in range(lo, hi) if tape.add_side[i] == BID]
            self._ask_add_min[row] = min(ask_adds) if ask_adds else None
            self._bid_add_max[row] = max(bid_adds) if bid_adds else None
            lo, hi = tape.span(tape.grid_hidden_lo, len(tape.hidden_seq), row)
            if hi > lo:
                self._hidden_min[row] = min(tape.hidden_price[lo:hi])
                self._hidden_max[row] = max(tape.hidden_price[lo:hi])

    def queue_ahead(self, row: int, side: int, price: int) -> int | None:
        """Displayed shares at ``price`` at decision ``row``; None beyond stored depth."""
        bids, asks = self.tape.levels(row)
        levels = bids if side == BID else asks
        for level_price, size in levels:
            if level_price == price:
                return size
        if not levels:
            return None
        worst = levels[-1][0]
        inside_depth = price > worst if side == BID else price < worst
        return 0 if inside_depth else None

    def place(self, row: int, side: int, price: int, qty: int) -> Quote:
        """A new quote decided at ``row``, joining the back of its price level."""
        if side not in (BID, ASK):
            raise ValueError("side must be BID or ASK")
        if type(price) is not int or type(qty) is not int or price <= 0 or qty <= 0:
            raise ValueError("price and qty must be positive integers")
        tape = self.tape
        active_ns = tape.grid_time_ns[row] + self.latency_ns
        priority = tape.grid_seq[row]
        rejected = False
        if self.latency_ns:
            index = bisect_left(tape.add_time_ns, active_ns)
            if index:
                priority = max(priority, tape.add_seq[index - 1])
            if self.post_only_on_arrival:
                opposite = -side
                for i in range(tape.grid_add_lo[row], index):
                    if tape.add_side[i] != opposite:
                        continue
                    level = tape.add_price[i]
                    if level <= price if side == BID else level >= price:
                        rejected = True
                        break
        quote = Quote(
            side,
            price,
            0 if rejected else qty,
            priority,
            active_ns,
            row,
            self.queue_ahead(row, side, price),
        )
        quote.rejected = rejected
        return quote

    def advance(self, quote: Quote, row: int, *, until_ns: int | None = None) -> int:
        """Shares filled during the interval after decision ``row``; updates the quote.

        ``until_ns`` stops the quote early (it was cancelled or replaced and the cancel
        took effect at that exchange time).
        """
        quote.last_fill = {}
        if quote.remaining <= 0:
            return 0
        tape = self.tape
        price = quote.price
        is_bid = quote.side == BID
        total = 0
        found = {"through": 0, "behind": 0, "crossing": 0, "hidden": 0}

        edge = self._bid_exec_min[row] if is_bid else self._ask_exec_max[row]
        if edge is not None and (edge <= price if is_bid else edge >= price):
            lo, hi = tape.span(tape.grid_exec_lo, len(tape.exec_seq), row)
            times, sides, prices = tape.exec_time_ns, tape.exec_side, tape.exec_price
            for i in range(lo, hi):
                if sides[i] != quote.side or not tape.exec_qty[i]:
                    continue
                t = times[i]
                if t < quote.active_ns or (until_ns is not None and t >= until_ns):
                    continue
                level = prices[i]
                through = level < price if is_bid else level > price
                if through or (level == price and tape.exec_order_seq[i] > quote.priority_seq):
                    total += tape.exec_qty[i]
                    found["through" if through else "behind"] += tape.exec_qty[i]

        if self.crossing_adds:
            edge = self._ask_add_min[row] if is_bid else self._bid_add_max[row]
            if edge is not None and (edge <= price if is_bid else edge >= price):
                lo, hi = tape.span(tape.grid_add_lo, len(tape.add_seq), row)
                opposite = -quote.side
                for i in range(lo, hi):
                    if tape.add_side[i] != opposite:
                        continue
                    t = tape.add_time_ns[i]
                    if t < quote.active_ns or (until_ns is not None and t >= until_ns):
                        continue
                    level = tape.add_price[i]
                    if tape.add_replaces[i] in quote.consumed:
                        quote.consumed.add(tape.add_order_id[i])
                    elif level <= price if is_bid else level >= price:
                        total += tape.add_qty[i]
                        found["crossing"] += tape.add_qty[i]
                        quote.consumed.add(tape.add_order_id[i])

        if self.hidden_through:
            edge = self._hidden_min[row] if is_bid else self._hidden_max[row]
            if edge is not None and (edge < price if is_bid else edge > price):
                lo, hi = tape.span(tape.grid_hidden_lo, len(tape.hidden_seq), row)
                for i in range(lo, hi):
                    t = tape.hidden_time_ns[i]
                    if t < quote.active_ns or (until_ns is not None and t >= until_ns):
                        continue
                    level = tape.hidden_price[i]
                    if level < price if is_bid else level > price:
                        total += tape.hidden_qty[i]
                        found["hidden"] += tape.hidden_qty[i]

        filled = min(quote.remaining, total)
        quote.remaining -= filled
        # Attribute the capped fill in a fixed order; the sources are not time-ordered
        # against each other, so this is an accounting convention, not a sequence.
        left = filled
        for name, amount in found.items():
            taken = min(left, amount)
            if taken:
                quote.last_fill[name] = taken
            left -= taken
        return filled


def interval_trade_extremes(tape: DayTape) -> tuple[list[int | None], list[int | None]]:
    """Per-interval extremes of displayed executions, split by the resting side.

    Returns ``(low_on_bids, high_on_asks)``: the lowest trade price among executions
    that hit resting bids and the highest among those that hit resting asks, for the
    interval after each decision. These reproduce the coarser "a print touched my
    quote" fill rule without any inferred aggressor flag.
    """
    low: list[int | None] = []
    high: list[int | None] = []
    for row in range(tape.n_rows):
        lo, hi = tape.span(tape.grid_exec_lo, len(tape.exec_seq), row)
        on_bids = [
            tape.exec_trade_price[i]
            for i in range(lo, hi)
            if tape.exec_qty[i] and tape.exec_side[i] == BID
        ]
        on_asks = [
            tape.exec_trade_price[i]
            for i in range(lo, hi)
            if tape.exec_qty[i] and tape.exec_side[i] == ASK
        ]
        low.append(min(on_bids) if on_bids else None)
        high.append(max(on_asks) if on_asks else None)
    return low, high
