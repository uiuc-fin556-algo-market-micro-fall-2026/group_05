# Project overview

Amaan Khan's Phase 1 request establishes UIUC FIN 556 Fall 2026 Group 5's intended
direction: reinforcement learning for inventory-aware market making, with future
comparison against fixed spread, inventory skew, volatility-adaptive, and analytical
strategies. These are candidate baselines, not confirmed experiments.

Working question: can an inventory-aware RL policy adapt more effectively than
conventional policies under common execution and risk assumptions? Effectiveness
must consider profitability, inventory risk, costs, and robustness together. RL may
underperform. Dataset feasibility may narrow this question after discovery.

Authority order: verified official requirements and a formal group proposal, when
available; the owner's explicit scope and privacy instructions; then the supplied
design reference. No formal proposal, rubric, teammate implementation, academic
paper, or pretrained model was supplied in this session. We therefore cannot claim
to have independently established a final approved research question.

Phase 2/3 work now includes an XNAS ITCH 5.0 decoder and book replay, with a real-session
validation gate still open. GLBX/CME SBE remains unsupported pending a matched schema.
This project still omits simulation, feature training, RL and empirical strategy
evaluation.

The original source describes a crypto market maker. Preserve its separation of
representation learning, control, and accounting while verifying every market-specific
assumption before adaptation. Avoid transferring quoted runtime or performance claims.
