# Future research methodology

No experiments have been performed. These are requirements for later phases.

- Split chronologically into training, validation and untouched test periods. Fit
  normalizers and supervised encoders only on training data. Purge future-label
  overlap near boundaries; prevent windows/episodes leaking across splits.
- Form observations only from information available at the decision time. Record
  source clock semantics locally before scheduling. Keep subsequent execution data
  inaccessible to feature generation and policy decisions.
- Compare candidate fixed-spread, inventory-skew, volatility-adaptive, analytical
  and RL policies on the same episodes, fill logic, risk limits, fees and capital.
  Calibrate parameters on training/validation only. RL superiority is a hypothesis.
- Keep cash, inventory, mark-to-market PnL, liquidation adjustments and reward separate.
  Define tick increments, currency, quantity units and contract multipliers correctly.
  Report gross and net PnL with fees/rebates and explicit maker/taker assumptions.
- Model quote activation/cancellation and boundary ordering explicitly. Vary queue,
  partial fills, latency, market impact and terminal liquidation assumptions. Historical
  trade-through evidence is not proof of a counterfactual fill.
- Validate data independently where possible. Detect gaps, duplicates, invalid books,
  stale clocks and inconsistent scaling before inference. Document excluded periods
  and uncertainty; do not silently repair data.
- Record permitted local provenance, code revision, resolved config, environments,
  seeds, label definitions, trained weights and normalization. Seeds alone do not
  guarantee accelerator determinism. Repeat runs where stochastic variation matters.
- Evaluate robustness across justified regimes and report uncertainty with temporal
  dependence in mind. Define benchmarks and hypothesis tests before examining test results.

Candidate metrics: gross/net PnL, inventory distribution and time-weighted exposure,
maximum drawdown, fill rates with explicit denominators, volume in defined units,
transaction costs, adverse-selection markouts at causal horizons, and risk-limit
violations. No metric or evaluation engine is implemented yet.

Actual observations, row-level artifacts, bulk datasets, models and checkpoints stay
outside GitHub. Permitted source metadata, aggregates and validation results may be
published under the current university and license rules. The tests use independently
invented values; the bounded data-pipeline check is not a strategy experiment.
