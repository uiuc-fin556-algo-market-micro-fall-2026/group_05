# XNAS order book reconstruction

The current reference backend streams classic PCAP, gzip PCAP, or Zstandard PCAP
through Ethernet/IPv4/UDP, MoldUDP64, and the supported NASDAQ TotalView-ITCH 5.0
messages. It keeps one order book per transport session and scopes active references
by `(instrument locate, order reference)`. Locate-to-symbol mapping is learned from
Stock Directory messages in that session. Prices are exact integer units of
`1e-4 USD`; quantity is integer shares. ITCH time is integer nanoseconds since
midnight Eastern. PCAP capture time is a separate integer Unix-epoch nanosecond
clock.

Add and replace messages create displayed orders; execute/cancel/delete/replace
messages remove or reduce the referenced order exactly once. Price levels are
incrementally aggregated and can be checked against constituent orders. Unknown
references, oversized reductions, malformed ITCH messages, conflicting duplicate
packets, and sequence gaps invalidate reconstruction. Identical duplicate message
overlap is skipped using a bounded recent-message cache. There is no arbitration or
recovery feed; validity does not return after a later start marker. A capture that
starts after the initial sequence and ITCH start event is incomplete even if its
subsequent messages are individually parseable.

The pipeline emits an exchange-time grid, defaulting to ten seconds. For a cutoff,
the last state built from observed events before that cutoff is used. Empty,
one-sided, locked, and crossed states remain explicit; model suitability is separate
from book integrity. No snapshot is evidence of capture-time availability: capture
clock monotonicity is reported separately and the pipeline does not claim latency
alignment. Never carry a book over an unknown sequence gap or transport/session
boundary.

This implementation is a historical displayed-book replay. It does not simulate
queue position, hidden liquidity, hypothetical orders, or fills for a strategy.
