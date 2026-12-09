# Prior work review

Reviewed 2026-12-08. Repository descriptions and reports are authors' accounts,
not independently reproduced findings. No code or datasets were copied or run.

## Previous course organization

The [Fall 2025 organization](https://github.com/uiuc-fin556-algo-market-micro-fall-2025)
was inspected using the signed-in browser and GitHub connector. Root inventories
were checked for all seven groups; READMEs were read where present.

| Repository | Verified scope and relevance | Limits / Phase 1 consequence |
| --- | --- | --- |
| [group_01](https://github.com/uiuc-fin556-algo-market-micro-fall-2025/group_01) | Venue/ETF arbitrage; staged packet processing, book conversion, Strategy Studio integration and automation. | Useful precedent for separating ingestion from research. Decoder correctness not audited. |
| [group_02](https://github.com/uiuc-fin556-algo-market-micro-fall-2025/group_02) | Contents endpoint reported empty. | No project findings available. |
| [group_03](https://github.com/uiuc-fin556-algo-market-micro-fall-2025/group_03) | Index and direct arbitrage; course parser adaptation; microprice and incremental strategy changes; setup and results documentation. | Highlights practical VM/tooling work and need for risk/cost validation. |
| [group_04](https://github.com/uiuc-fin556-algo-market-micro-fall-2025/group_04) | VWAP/imbalance; Python prototype and C++ Strategy Studio implementation; explicitly differing execution behavior. | Particularly relevant to passive quoting; compare execution assumptions before comparing policies. |
| [group_05](https://github.com/uiuc-fin556-algo-market-micro-fall-2025/group_05) | Weighted book imbalance strategy, C++ source, analysis notebook, report, setup commands. | Historical Group 5 is a separate team; do not inherit its objectives or settings. |
| [group_06](https://github.com/uiuc-fin556-algo-market-micro-fall-2025/group_06) | Brief README links a final report; root has loader, signal, execution and backtest modules. | README alone insufficient to assess methodology; report PDF not reviewed. |
| [group_07](https://github.com/uiuc-fin556-algo-market-micro-fall-2025/group_07) | Contents endpoint reported empty. | No project findings available. |

Across these examples, code plus setup instructions, strategy rationale, analysis,
reports and sometimes demo material appear together. This suggests a reproducible
research artifact is appropriate; it does not establish a mandatory current template.
No matching-engine implementation was audited.

## Supplementary references

[MPID-Latency-Tracking](https://github.com/mak1867/MPID-Latency-Tracking): README
and repository layout describe cross-market latency research using exchange events,
separate extraction and analytics stages, chunked processing, tests and timestamp
alignment. Relevant to future validation and clock handling, rather than an RL market
maker. Source descriptions and reported counts are not entirely consistent; do not
reuse its offsets, schema assumptions, or results as ground truth.

[HFT-strategies](https://github.com/tomoyoshki/HFT-strategies): README and
[final report](https://github.com/tomoyoshki/HFT-strategies/blob/main/FinalReport.md)
describe an IEX parser, Strategy Studio, Kalman/RL/LSTM directions, automation and
analysis. Relevant to staged integration and documenting limitations. Not evidence
that our intended C-PPO or feature backbone is available or verified.

[Professor's site](https://davidl.web.illinois.edu/) also links historical tick-database,
packet, matching-engine and ML projects. Those linked implementations were not
audited. Confirm licensing and academic-integrity permission before any reuse;
public visibility alone does not authorize copying. Current work is original.
