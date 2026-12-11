# Project roadmap

The group divides work into three components. Part 1 is implemented and handed off;
Parts 2 and 3 remain team work. Do not treat proposed research settings as finalized.

## Part 1 — historical market data (complete)

The pcapmbo-first XNAS pipeline generated and validated five date-scoped Parquet
datasets for AAPL, NVDA, and TSLA. It includes order-level events, a separate
normalized trade tape, reconstructed books, and causal 10-second snapshots. See
[the Part 1 handoff](PART1_HANDOFF.md) and
[aggregate validation](PART1_VALIDATION.md). April 7 has clean reported book checks
and complete input-file processing, but no end-of-session marker; session coverage is
not verified for that date.

## Part 2 — order queue and execution simulation

Implement queue state from the chronological MBO event contract, using a verified
initialized state before each episode. Apply normalized resting-order `C` rows once;
`T` and `F` are informational book rows. Use the later trade tape only on the execution
path, document queue/latency/impact/fee assumptions, and do not claim that a market
print guarantees a hypothetical fill. See the handoff's runnable event-batch example.

## Part 3 — features, RL, and evaluation

Agree team-wide on provisional observation windows, inventory and actions, accounting,
training/validation/test splits, baselines, and uncertainty analysis. Keep policy
observations free of later executions. The suggested chronological split is documented
in the handoff and remains a recommendation. Fit all preprocessing on training data
only; do not cross dates, split boundaries, sessions, or invalid intervals.

## Shared open questions

Confirm course proposal/rubric and data-sharing permission; establish actual availability
clock and exchange-calendar treatment; determine whether April 7 needs additional
end-boundary evidence for the planned stress-test episodes; agree execution and
accounting assumptions; verify any desired C-PPO or pretrained-model implementation
rights. GLBX/CME remains unsupported without the matching historical SBE schema and
verified semantics. No profitability or empirical policy result has been measured.
