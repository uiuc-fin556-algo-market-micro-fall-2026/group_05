# Part 1 aggregate validation

This report records aggregate metadata from the completed local run. Raw captures,
row-level Parquet data, private report files, and machine-specific paths remain on the
approved VM. The figures below are measured from the per-date validation reports and
Parquet outputs; they are not upstream benchmarks or empirical strategy results.

## Per-date results

| Trading date | Input files processed / available | Packets | ITCH messages | MBO rows | Trade rows | Snapshots (suitable) | Output bytes | Elapsed | Book integrity | Session coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2025-03-18 | 103 / 103 | 490,141,571 | 725,173,163 | 26,792,819 | 885,497 | 17,277 (17,277) | 704,676,545 | 1,279.869 s | Clean | Verified |
| 2025-03-19 | 103 / 103 | 475,858,028 | 714,543,184 | 26,552,154 | 766,223 | 17,277 (17,277) | 697,512,577 | 1,221.412 s | Clean | Verified |
| 2025-03-21 | 103 / 103 | 477,089,762 | 680,287,062 | 24,122,386 | 680,035 | 17,277 (17,277) | 633,793,978 | 1,192.604 s | Clean | Verified |
| 2025-04-07 | 102 / 102 | 1,237,885,706 | 2,365,165,018 | 79,406,078 | 2,513,079 | 17,277 (17,277) | 2,007,648,786 | 3,651.684 s | Clean | **Incomplete: no end marker** |
| 2025-04-25 | 103 / 103 | 450,039,542 | 624,561,066 | 22,135,679 | 900,094 | 17,277 (17,277) | 605,494,871 | 1,078.417 s | Clean | Verified |
| **Total** | **514 / 514** | **3,131,014,609** | **5,109,729,493** | **179,009,116** | **5,744,928** | **86,385 (86,385)** | **4,649,126,757** | — | — | **4 verified; 1 incomplete** |

The total bytes above are the sum of the five date directories (validation reports,
manifests, and Parquet files); the dataset root also contains its root manifest. The
current full output tree is approximately 4.33 GiB. It remains outside Git.

## Per-date, per-instrument event and trade rows

| Date | Symbol | MBO event rows | Trade rows | Suitable snapshots |
| --- | --- | ---: | ---: | ---: |
| 2025-03-18 | AAPL | 5,369,256 | 123,818 | 5,759 |
| 2025-03-18 | NVDA | 13,364,079 | 453,890 | 5,759 |
| 2025-03-18 | TSLA | 8,059,484 | 307,789 | 5,759 |
| 2025-03-19 | AAPL | 5,093,433 | 132,035 | 5,759 |
| 2025-03-19 | NVDA | 12,629,605 | 368,160 | 5,759 |
| 2025-03-19 | TSLA | 8,829,116 | 266,028 | 5,759 |
| 2025-03-21 | AAPL | 4,822,221 | 130,639 | 5,759 |
| 2025-03-21 | NVDA | 9,568,928 | 270,146 | 5,759 |
| 2025-03-21 | TSLA | 9,731,237 | 279,250 | 5,759 |
| 2025-04-07 | AAPL | 19,900,257 | 552,463 | 5,759 |
| 2025-04-07 | NVDA | 47,539,638 | 1,293,514 | 5,759 |
| 2025-04-07 | TSLA | 11,966,183 | 667,102 | 5,759 |
| 2025-04-25 | AAPL | 4,435,978 | 122,856 | 5,759 |
| 2025-04-25 | NVDA | 9,331,431 | 375,088 | 5,759 |
| 2025-04-25 | TSLA | 8,368,270 | 402,150 | 5,759 |

Each date has matching Parquet metadata and validation-manifest row counts. All five
dates contain AAPL, NVDA, and TSLA in all three tables. Per date and symbol, snapshots
are on an exact 10-second epoch grid with 5,759 suitable rows. Aggregate causal checks
found no snapshot with a last-applied `ts_event_ns` at or after its observation cutoff.
Schemas match across dates.

## Integrity and coverage

For every date, all selected input files were processed and initialization was
verified. Decoder statistics report zero sequence-gap sessions, duplicate and partial
duplicate packets, malformed packets, unknown-order references, oversized reductions,
and `F_MAYBE_BAD_BOOK` groups. The synthetic regression tests also verify the
`F_LAST`-terminated execution triple and that only its `C` row reduces displayed
quantity. These aggregate checks do not replace independent exchange reconstruction
or prove policy-time availability.

Four dates have an observed end-of-session marker and report complete session coverage.
April 7 processed all 102 available files, has one initialized transport session, no
reported gaps, and clean book-integrity counts, but reports zero end-of-session
markers. Its `session_coverage_complete` remains false. Complete file processing and
clean book integrity do not prove that the capture includes the exchange session end.
Individual suitable observations may be used after clock checks; do not use April 7
for session-end-dependent episode boundaries without additional source evidence.

The pipeline keeps exchange event time and capture receive time as separate integer
UTC nanoseconds. Actual decision availability-time alignment has not been verified.
The normalized pcapmbo data does not preserve raw trade match IDs or correction/break
linkage, exact P/Q/printable-C origin, raw administrative messages, or transport
session IDs in the event rows. See [the data contract](PART1_HANDOFF.md).

## Check provenance

The completed dataset reports and Parquet files were generated locally with
`pcapmbo[arrow]==0.1.0`; the integration path pins the version because collection of
decoder statistics depends on that release's internal streaming API. Synthetic tests
exercise format and reconstruction boundaries. The full replay is not repeated by
repository tests. Revalidate each private date's manifest before downstream use.
