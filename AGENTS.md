# AGENTS.md

## Engineering Principles
- Do not preserve backward compatibility. Remove obsolete paths instead of adding compatibility layers, fallbacks, or migrations.
- Choose the simplest implementation that fully meets the current requirements. Avoid speculative abstractions, configuration, and indirection.
- Grow the system in layers. Start from the smallest version that works end to end, and add each new capability on top of a product that already works. Never trade a working product for unfinished complexity.
- Keep components modular and concerns clearly separated.
- Prefer established, well-maintained libraries when they reduce overall complexity or improve reliability. Do not reimplement common functionality without a clear reason.
- Lean on the dependencies already in the project before writing your own implementation or adding packages. Do not assume a library lacks a capability without checking its documentation and types.
- Make architectural decisions for the long term (clean module boundaries), while keeping implementations inside them simple.

## Multi-Agent Roles & Collaboration Protocol
This repository is built collaboratively by three agents with distinct roles:
- **Gemini (via Antigravity / `agy`) — Main Orchestrator & Primary Reviewer:** Owns architecture, vertical-slice specs, quant/ML design, final sign-off, and conflict resolution.
- **DeepSeek V4.1 Flash (via OpenCode Go) — Main Worker:** Owns implementation, refactoring, unit tests, and running local verification commands.
- **Claude Haiku 5.5 (via OpenCode Go) — Secondary / Adversarial Reviewer:** Audits high-risk logic (UTC timestamp alignment, lookahead leakage, walk-forward splits, JSON schema parsing, error handling) in read-only mode.

### Non-Negotiable Collaboration Rules
1. **Verify Before Suggesting Changes:** Before flagging a bug or proposing a rewrite, reviewers (Gemini or Claude) must inspect the actual file, test output, and runtime behavior. If uncertain about *why* DeepSeek implemented something a certain way, **ask DeepSeek to clarify its intent and evidence first** before requesting changes.
2. **No Blind Acceptance:** DeepSeek must never blindly apply a reviewer's suggestion without verifying it against the codebase, library docs/types, and `pytest`. If a review comment contradicts actual runtime behavior, API schemas, or tests, DeepSeek must push back with concrete evidence (file path, line number, test output).
3. **Evidence Over Opinion:** Every review comment must cite a specific file/line and classify severity as `BLOCKER` (bug, leakage, broken invariant) or `NIT` (optional polish). Never block a slice over `NIT`s.
4. **Loop Cap (Max 2 Rounds):** If a disagreement between DeepSeek and Claude Haiku is not resolved in 2 exchanges, escalate to **Gemini (Orchestrator)** with both sides' evidence for a final binding decision.

## Project Invariants (HengSeng Sentiment Agent)
- **No silent fallbacks or mock data:** If Apify, Exa, or yfinance fails, raise an explicit error or log a failed record. Never silently substitute synthetic/placeholder data.
- **Strict UTC & zero lookahead:** Every timestamp (social posts, news, OHLCV bars) must be timezone-aware UTC (`TIMESTAMPTZ`). Features predicting bar `t+1` may only use data strictly timestamped `<= close(t)`.
- **Predict returns, not raw prices:** Train on and predict log returns, then reconstruct `P_{t+1}` from `P_t`. Never use random k-fold CV; only expanding-window walk-forward splits with a purge/embargo gap.
- **Structured LLM outputs only:** Enforce strict Pydantic JSON schemas via API structured outputs (`response_format`), check `finish_reason` (`length` / `content_filter`), and log failures to `failed_extractions`. Never regex-parse freeform LLM prose.
- **Verify before handoff:** Every slice must pass `pytest` (including UTC leakage and schema tests) before being marked ready for review.