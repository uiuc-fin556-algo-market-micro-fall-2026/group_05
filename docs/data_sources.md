# Data sources: generic discovery contract

No financial data, identifying sample information, dataset inventory, paths, protocol
metadata observed from files, or derived outputs may be pushed to GitHub. Keep detailed
source findings in an authorized local location outside this repository. This document
records questions and design requirements only, without describing supplied data.

The `marketmaker inventory` command records filesystem metadata only (relative entries,
file sizes and modification times); it reads no file contents. Always pass an explicitly
authorized root and a private output path outside the checkout. The utility is bounded
by entry and depth limits and refuses to overwrite its output. Inventory contents are
private even when they contain no market records.

Future adapters may need compressed packet captures, structured text exports, or an
authorized database. A compression extension or file label does not prove an exchange,
protocol version, session completeness, instrument or event semantics.

Before implementing any reader, verify locally:

1. Owner-approved directories, data-use permissions, external AI restrictions and
   whether even metadata can be sent to a service. Do not scan the whole VM.
2. File/container/compression signatures, packet link layers, transport framing,
   protocol versions and message templates against official documentation.
3. Source clock domains, timestamp resolution, epoch/time zone and daylight-saving
   handling; distinguish capture, exchange and actual availability time.
4. Instrument definitions, price scale, tick increments, quantity units, currency,
   contract multipliers, expiry/roll conventions and trading-session calendars.
5. Order-level versus price-level semantics, side encoding, trade aggressor evidence,
   sequence scope, reset markers, corrections, duplicates and gap recovery.
6. Book initialization, snapshots/replay prerequisites, completeness and independent
   validation sources. A midstream sample may not initialize a valid book.
7. Export columns, multiple timestamp meanings, update/delete semantics, additional
   fields, database engine/schema, approved queries and existing course parsers.
8. Actual coverage and quality before choosing an instrument or primary source.

Database access is not implemented; no DSN is requested or loaded. Do not create
connection strings speculatively. Configuration stores only generic paths locally;
never publish a populated machine configuration. Missing metadata remains missing.
Do not equate a trade side with order side or guess undocumented protocol fields.

Phase 2 should select the smallest practical authorized source supporting valid causal
observations and defensible execution assumptions. It must not start large-scale
processing before this discovery gate is satisfied. Samples alone do not establish
research suitability. No data-specific adapter or decoder is implemented in Phase 1.
