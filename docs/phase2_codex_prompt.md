# Phase 2 history and current status

Phase 2 discovery has progressed beyond the original handoff. Read README.md,
AGENTS.md, docs/data_sources.md, docs/implementation_status.md and docs/validation.md
for current source findings and implemented commands. This file is retained only to
explain the original scope; it is not a new teammate prompt.

Prior bounded inspection found an XNAS candidate consistent with Ethernet/VLAN,
IPv4/UDP, MoldUDP64 and TotalView-ITCH 5.0, and a GLBX candidate with CME MDP/SBE-like
framing. XNAS has a synthetic-tested decoder and bounded actual initialized-prefix
validation. CME support remains blocked on a matched schema/template set. Detailed
inventories and row-level records remain local.

The current contributor policy allows permitted source descriptions, schemas, metadata,
aggregate findings and validation statistics to be published subject to university and
data-license rules. Raw captures/payloads, row-level records, bulk datasets, historical
snapshots/trades and credentials must never enter Git. External-AI transmission needs
separate authorization.
