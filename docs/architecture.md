# Architecture and provisional decisions

This architecture describes the current foundation and XNAS market-data pipeline, plus
future feature, environment, policy and evaluation layers. See implementation_status.md
for the verified implementation boundary.

```mermaid
flowchart TD
    A[Authorized local sources] --> N[Source-specific adapter and normalization]
    N --> B[Venue-specific book reconstruction and validation]
    B --> S[Causal snapshots at decision time]
    S --> F[Features fitted using training data only]
    F --> O[Observation plus current inventory]
    O --> P[Heuristic / analytical / learned policy]
    P --> Q[Quoting decision]
    Q --> E[Environment: execution, cash, position, reward]
    N --> T[Later trades withheld from observations]
    T --> E
    E --> O
    E --> V[Evaluation on common held-out episodes]
```

## Boundaries

| Layer | Owns | Future contract / integrity checks |
| --- | --- | --- |
| Data access / normalization | Authorized readers, source provenance, documented event semantics | Preserve clocks, sequences, missing fields and original units. Do not equate order-level and price-level updates. |
| Order book | Venue-specific initialization, incremental state and recovery | Detect gaps, reset boundaries and invalid/crossed states before producing research snapshots. |
| Features | Causal windows, fitted transformations, learned representations | Inputs must have become available by decision time; missing clock evidence prevents causal claims. |
| Environment | Quote lifecycle, fills, inventory, cash, fees, marks and reward | Policy sees only observations, never future trade summaries. Keep accounting PnL separate from shaped reward. |
| Policy / strategies | Observation to quote decision | No database access or fill authority. Enforce instrument tick and inventory rules once verified. |
| Evaluation | Common episodes, metrics and uncertainty | Fair comparisons, chronological holdouts and sensitivity to execution assumptions. Results remain local. |

The Market Data and Order Book rows include the XNAS adapter described in
docs/data_sources.md; remaining rows are conceptual contracts. Defer a universal event
union and full package hierarchy until more source semantics are known. Changing
source primarily affects adapters and reconstruction, but may also reduce observable
depth or execution information and require feature/environment changes.

## Source architecture to preserve

The supplied crypto design uses 50 historical snapshots, CNN plus self-attention,
a 192-dimensional representation, supervised future-movement pretraining followed
by a frozen encoder, and inventory appended to the policy observation. Its actor–critic
policy is called C-PPO. Preserve that name without guessing its exact algorithm.
No model source, checkpoint, loss specification, or reproducible implementation was supplied.

Two normalized actions in [0,1] control center bias against inventory and quote width.
The source uses spread-relative action caps (5x and 10x) and touch constraints. Exact
mapping, signs, tick rounding, minimum width and inventory scaling need verification;
no currency-denominated constants are imported into this foundation.

Provisional defaults: 10,000,000,000 ns per decision, 30 decisions per episode,
50 snapshots per window, embedding dimension 192. These imply a five-minute episode
but are configurable research settings. No instrument, tick, multiplier, inventory
limit, penalty coefficient or monetary action cap is assumed.

Original reward: change in mark-to-market PnL minus a quadratic inventory penalty.
Future accounting must define currency, multiplier and inventory units, fees, initial
cash, marks and terminal treatment independently from the reward's penalty coefficient.

## Execution design caveats

The source checks subsequent opposing-side trades against the quote: seller-initiated
prints at/below the bid, buyer-initiated prints at/above the ask. It assumes full size,
fills at the quoted price, no queue position, no latency, no impact, zero fees and
terminal flattening at midpoint. A real print establishes trading activity, not that
our hypothetical order would have filled. Identical optimistic assumptions can still
bias different strategies differently. Midpoint liquidation is not an executable-price
guarantee. All require sensitivity analysis before empirical conclusions.

Trade aggressor side may be unknown. Do not replace it with resting-order side or an
undocumented flag. If only interval extremes are retained, intrainterval event ordering
and multiple-fill accounting may be lost. Preserve the underlying chronological tape
locally until execution semantics are resolved.

Use a documented availability-time cutoff and explicit interval boundaries. An event
at a decision boundary must not be used both as prior observation and future execution.
Resolve exchange/capture clock relationships before choosing a scheduling clock.
Window splits must purge label-horizon overlap and respect episode/window boundaries.
Cached features need local provenance for encoder, normalization, source and split;
row-level caches and model artifacts stay outside Git. Permitted aggregate summaries may
be published when university and data-license rules allow it.

The source's rapid-training and prior validation claims are not measured here.
Independent validation is a future acceptance requirement, not an accomplished result.

## Engineering decisions

Python >=3.11 enables standard-library TOML, dataclasses and enums without mandatory
third-party runtime dependencies. pytest and Ruff are development-only. Decimal prices
and sizes avoid silent binary rounding; integer timestamps preserve nanoseconds. Negative
prices remain representable, quantities are validated by context, and missing information
stays None. The current top-of-book type is arithmetic input, not a full snapshot or book.

Future dependency groups, to add only when required: data (zstandard, dpkt, PyArrow,
possibly DuckDB); ML (NumPy, PyTorch, Gymnasium, an algorithm library after verification);
analysis/visualization (SciPy, Matplotlib). No empty or speculative install extras are
advertised. CPU is the default; device configuration is only a request and does not
validate hardware. Linux/macOS support is CI-configured, not locally proven on both.
