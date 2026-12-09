# Development roadmap

The project implements a tested XNAS ITCH 5.0 replay path. The actual-data gate remains
bounded: choose a single instrument/session only after initialization, continuity, depth
and trade checks pass. No simulator, policy or RL work is in scope for this handoff.

## Phase 1 — Foundation

Configuration, domain values, arithmetic, diagnostics, CI, docs and synthetic checks.

## Phase 2 — Data discovery

Bounded local discovery identified XNAS capture framing consistent with Ethernet/VLAN,
IPv4/UDP, MoldUDP64 and ITCH 5.0. GLBX packets look CME MDP/SBE framed, but exact schema
and template semantics are unresolved. A neighboring personal parser was not verified
as an approved course tool and was not reused. Actual coverage and source-specific
inventory stay outside Git; publish only permitted aggregate findings.

## Phase 3 — Parsing and book reconstruction

The implemented XNAS command parses a configured session, normalizes ITCH messages,
tracks sequence integrity, replays market-by-order changes, writes validity-gated top-K
snapshots, and creates a separate trade/correction tape and aggregate validation report.
Synthetic end-to-end tests pass. Run a bounded actual session before selecting an
instrument or claiming useful research coverage. GLBX support waits for the matching
historical schema and independent validation.

## Phase 4 — Research environment (not authorized here)

Future work: causal features, environment accounting, quote lifecycle, fill assumptions,
and non-RL baselines. Keep observations separate from subsequent execution events.

## Phase 5 — Models and evaluation (not authorized here)

Verify the intended backbone and C-PPO details; then decide on training, baselines,
chronological splits and robust evaluation under the course proposal.

## Phase 6 — Research deliverables

Formal rubric, report/presentation and contribution expectations remain unresolved.
Apply current data-use policy; do not modify the official course repository without a
new explicit instruction.
