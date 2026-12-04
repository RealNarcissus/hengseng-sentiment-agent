# Cross-Exchange Sentiment & Price Prediction Engine (`hengseng-agent`)

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-1.4%2B-FFF000?logo=duckdb&logoColor=black)
![Tests](https://img.shields.io/badge/Tests-518%20passed-0B7A4B)
![License: MIT](https://img.shields.io/badge/License-MIT-14181F)

**Cross-Exchange Multilingual Sentiment & Causal Next-Bar Price Prediction Engine for HKEX & KRX Equities**

---

## TL;DR

**What it does:** Zero-lookahead Python + DuckDB pipeline ingesting `1h`/`1d` OHLCV bars (`yfinance`), multilingual social threads (`Apify` LIHKG, Naver, Telegram), and news (`Exa`) to compute causal 3-method support/resistance, schema-enforced LLM sentiment, and next-bar return forecasts across `10` HKEX & KRX stocks.

```bash
hengseng ingest-all && hengseng extract-signals && hengseng train-predict && hengseng verify-predictions && hengseng render-report
```

- **Ablation (`matched_sentiment`, `n=290` / ~5 days):** No OOS predictive edge was found—all 4 stages trail zero-return drift on `RMSE` (`0.01409–0.01426` vs. `0.01322`) and `Price MAPE` (`0.91–0.93%` vs. `0.81%`), with `40.2%–45.4%` direction accuracy, `-0.14` IC, and negative net Sharpe under `12 bps` hourly costs.
- **Live Dec 4 Settlement (`40/40 Verified`):** Reconciling `10` correlated opening bars × `4` stages validates immutable forward ledger settlement (`S4 RMSE 0.02415`, `S3 8/10 80% PI`) as an operational check, not statistical proof of alpha.
- **Golden Eval (`v1`, `n=36`):** Held-out LLM extraction (`n=12`) is weaker than `dev` (`n=24`) at `66.7%` direction and `58.3%` off-topic accuracy vs. `95.8%`, directly motivating the `relevance_confidence >= 0.5` gate.
- **Caveats:** Social coverage is sparse on HKEX (`90` HKEX vs. `974` KRX raw posts), and `data/hengseng.duckdb` is gitignored so live re-runs pull fresh windows while offline `pytest` verifies invariants deterministically.

---

## Executive Overview

- **Strict Causality Across Every Clock:** Normalizes every OHLCV bar, social thread, news article, and derived support/resistance zone into timezone-aware UTC (`TIMESTAMPTZ` in DuckDB). Rejects naive timestamps, date-only strings, and `00:00:00Z` midnight placeholders, while masking mutable engagement snapshots (`likes`, `views`, `followers`, `exa_score`) whenever `scraped_at` or `ingested_at` postdates the causal cutoff.
- **Boundary-Safe Multilingual Attribution:** Matches Traditional Chinese, Simplified Chinese, Hangul, English company names, and padded local numeric codes while guarding against CJK/Korean currency/quantity suffixes (`1810원`, `3690萬`, `0981股`) and colliding prefixes (`阿里山`, `현대차증권`).
- **Reliable Structured LLM Extraction:** Runs a prefix-cached, micro-batched `asyncio` extractor against `BatchExtractionResponse` JSON schemas (`response_format`), routing `length` truncations into recursive binary splits / token expansion and logging `content_filter`, validation contradictions, and exhausted transients to `failed_extractions` for idempotent recovery.
- **Regime-Fair Purged Walk-Forward Validation:** Separates `full_history` technical evaluation (`1,975` OOS rows) from `matched_sentiment` 4-stage ablation (`290` OOS rows) using expanding-window purged splits (`1`-bar purge + `1`-bar embargo = `2h` wall-clock gap), reconstructing `P̂_{n+1} = P_t · exp(r̂_{t+1})` and charging `12 bps` one-way turnover cost.
- **Auditability & Zero-Dependency Reporting:** Persists forward forecasts into `prediction_ledger` for post-close settlement via `verify-predictions`, and renders a zero-JavaScript, single-file interactive HTML report (`render-report`) with inline server-rendered SVGs.

### System Architecture

```mermaid
flowchart LR
    subgraph S1["1. Ingestion and Market Alignment"]
        YF["yfinance 1h and 1d Bars"] --> ALN["UTC Calendar and Window Gate"]
        AP["Apify: LIHKG / Naver / Telegram"] --> TM["Multilingual Ticker Matcher"]
        EX["Exa Multilingual News"] --> TM
        TM --> ALN
    end

    subgraph S2["2. DuckDB TIMESTAMPTZ Store"]
        ALN --> DB["ohlcv_bars, raw_posts, news_articles"]
        DB --> SR["Causal 3-Method S/R Engine"]
    end

    subgraph S3["3. Structured LLM Extraction"]
        DB --> EXT["AsyncSentimentExtractor (Strict JSON Schema)"]
        EXT --> OK["extracted_signals"]
        EXT --> ERR["failed_extractions (Resumable)"]
    end

    subgraph S4["4. Modeling and Purged Walk-Forward CV"]
        DB --> FM["Causal Feature Matrix (19 -> 31 -> 47 -> 53)"]
        SR --> FM
        OK -->|"relevance_confidence >= 0.5"| FM
        FM --> CV["4-Fold Purged CV (1h Purge + 1h Embargo)"]
        CV --> ABL["4-Stage Ablation Metrics"]
        CV --> LED["prediction_ledger (P_n+1 and 80% PI)"]
    end

    subgraph S5["5. Settlement and Offline Reporting"]
        LED --> VER["verify-predictions (Realized 1h Close)"]
        ABL --> RPT["CSS-Only HTML Reports (Editorial and Bento, 15 SVG Charts)"]
        LED --> RPT
        OK --> RPT
    end
```

---

## Core Engineering Guarantees (Zero-Leakage & Causality)

Every module enforces strict temporal ordering at ingestion, storage, feature construction, validation, and reporting time:

1. **UTC-Only Storage & Boundary Validation (`time_utils.py`, `storage/schema.py`):**
   - `ensure_utc` accepts timezone-aware `datetime` values or ISO-8601 strings with explicit offsets and normalizes them to `ZoneInfo("UTC")`. Timezone-naive timestamps, booleans, non-strings, and bare calendar dates (`YYYY-MM-DD`) raise immediately.
   - DuckDB tables store every timestamp in `TIMESTAMPTZ` with SQL `CHECK` constraints (`bar_end_utc > bar_start_utc`, `target_bar_open_utc >= as_of_close_utc`, `target_bar_close_utc > target_bar_open_utc`).
2. **Exact Exchange Session Calendars (`calendar.py`, `ingestion/market.py`):**
   - **HKEX (`Asia/Hong_Kong`, `HKD`):** Morning (`09:30–12:00` HKT) and afternoon (`13:00–16:00` HKT) continuous sessions; `yfinance` `1h` bars map via an explicit bucket table handling Yahoo's `12:30` afternoon-open bucket (`13:00–13:30` HKT) and the `15:30–16:10` HKT closing auction (`08:10 UTC`).
   - **KRX (`Asia/Seoul`, `KRW`):** Continuous `09:00–15:30` KST (`00:00–06:30 UTC`) session. Because Yahoo's `1h` feed emits only `09:00..14:00` KST (`06:00 UTC` bar end) while `1d` spans the full close to `15:30` KST, intraday pipelines explicitly distinguish the final `1h` bar from the official daily settlement bar.
   - Trailing unsettled daily bars (`Close` / `Adj Close` `NaN`) are logged as `SkippedBar`; unrecognized timestamps fail loudly instead of fabricating intervals.
3. **Midnight-Placeholder & Future-Post Filtering (`ingestion/exa_news.py`, `ingestion/apify_social.py`):**
   - Exa results with missing timestamps, bare `YYYY-MM-DD` dates, or any offset-normalized `00:00:00` UTC placeholder (`utcoffset() == 0` at midnight, such as `2026-12-01T00:00Z` or `2026-12-01T00:00:00-00:00`) are rejected and counted in `NewsIngestReport`, whereas genuine local midnights like `2026-12-02T00:00:00+09:00` (`15:00:00Z`) are preserved. Campaign query parameters (`fbclid`, `gclid`, `mc_cid`, `mc_eid`) are stripped before hashing URLs into `article_id`.
   - Social ingestion keeps only items inside `[as_of_utc - lookback_days, as_of_utc]`, never attributes a post from search keywords alone, and parses replies/threads from LIHKG across three actor modes (`search`, `thread-list` on finance category `15`, and capped `thread` fetches).
4. **Boundary-Safe Multilingual Attribution (`ingestion/ticker_matcher.py`):**
   - Multi-ticker attribution emits one row per matched universe symbol (`PRIMARY KEY (source, post_id, symbol)` and `(article_id, symbol)`).
   - `CODE_SUFFIX_GUARD` prevents numeric codes (`0700`, `0981`, `1810`, `3690`, ...) from matching prices, share counts, or currencies (`1810원`, `3690萬`, `0981股`, `1810%`), and `_ALIAS_GUARDS` rejects overlapping compound names (`阿里(?!山)`, `현대차(?!증권)`, `삼전(?!역)`).
   - Generic sector terms (`반도체`, `배터리`, `芯片`) and conglomerate parents (`Samsung`, `삼성`, `Hyundai`) are intentionally excluded from matching to prevent artificial sentiment spillover.
5. **Observation-Time Engagement & Score Masking (`ingestion/alignment.py`):**
   - Archival text membership uses `published_at in (as_of - lookback, as_of]`, whereas mutable snapshot columns (`likes`, `dislikes`, `reposts`, `replies`, `views`, `author_followers`, `is_holder_verified`) are SQL-masked to `NULL` unless `scraped_at <= context_bar_close_utc` (accompanied by `engagement_is_causal`), and `exa_score` is masked unless `ingested_at <= context_bar_close_utc`. `raw_payload` is excluded by default so unreviewed actor `ai_*` annotations cannot leak into features.
6. **Per-Timestamp Causal Support/Resistance (`analytics/support_resistance.py`):**
   - Recomputes S/R per timestamp `t` using only bars with `bar_end_utc <= t` across three weighted methods capped within `15%` of spot (`MAX_LEVEL_DISTANCE_PCT = 0.15`):
     - **Swing-Pivot Fractals (`weight = 1.0`):** `1d` (`2/2` left/right bars) and `1h` (`3/3` left/right bars, sub-weight `0.6`), confirmed strictly after `k + right` bar close and merged via complete-linkage clustering with `30`-day recency half-life.
     - **Volume Profile HVNs (`weight = 0.9`):** `48`-bin volume-at-price histogram peaks (`scipy.signal.find_peaks` prominence `>= 5%` of total volume).
     - **Adaptive Round Numbers (`weight = 0.65`):** Dynamic price step (~`1%–4%` of spot) spanning `HKD` and `KRW` scales.
7. **Invariance Verification (`tests/`):**
   - Automated tests verify that future price shocks and post-cutoff sentiment blasts cannot alter past feature rows (`tests/test_features.py`), future bars cannot change past S/R levels (`tests/test_support_resistance.py`), and extraction, feature construction, and HTML rendering are bit-for-bit identical under `UTC` and `TZ=Asia/Seoul` (`tests/test_llm_extractor.py`, `tests/test_features.py`, `tests/test_reporting.py`).

---

## AI Systems Design & Extraction Reliability

### Why a Deterministic `asyncio` DAG Over a Tool-Calling Loop

Financial signal pipelines require bounded token spend, strict schema guarantees, incremental recovery, and exact temporal reproducibility. Instead of delegating orchestration to an open-ended ReAct tool-calling loop, `hengseng-agent` executes a deterministic, stage-isolated Python `asyncio` DAG (`AsyncSentimentExtractor` + `storage/writers.py`):

- **Bounded Cost & Latency:** Micro-batches (`DEFAULT_BATCH_SIZE = 16`, `DEFAULT_MAX_CONCURRENCY = 3`) process only un-extracted rows for `(source, source_item_id, symbol, prompt_version)` without multi-turn planning drift.
- **Transactional Partial Persistence:** Each settled HTTP batch writes directly to DuckDB (`extracted_signals` / `failed_extractions`) via callback before any subsequent batch is scheduled, so rate-limit storms or fatal `4xx` errors never forfeit completed work.
- **Prefix Caching & Prompt-Injection Isolation (`extraction/llm_sentiment.py`):** Calls share a byte-identical static `SYSTEM_PROMPT` + multilingual few-shot prefix (Cantonese `0700.HK` sarcasm/target, Korean `005930.KS` `만원 = 10,000 KRW` scaling, macro/off-topic rejection), followed by a single `<posts>` XML batch where bodies (`<= 1,200` chars) are XML-escaped and stripped of control characters and UTF-16 surrogates.
- **Response-First Schema Validation:** Calls `chat.completions.create(..., response_format=type_to_response_format_param(BatchExtractionResponse), temperature=0)` so token `usage` and raw completions remain inspectable before per-item Pydantic validation (`extra="forbid"`). Contrarian sign mismatches (`bullish` with `score <= 0`, `bearish` with `score >= 0`, `neutral` with `|score| > 0.2`) reject only the offending item into `failed_extractions`.
- **Error-Class & Finish-Reason Recovery:**
  - `finish_reason == "length"`: multi-item batches split recursively (`len // 2`); single items double `max_tokens` (`4096 -> 8192`) once before failing cleanly.
  - `content_filter` & per-item `ValidationError`: logged atomically to `failed_extractions` with `raw_response`.
  - Transient errors (`408`, `429`, `500`, `502`, `503`, `504`, timeout/connection): exponential backoff respecting `Retry-After` (up to `4` retries, `30s` cap); fatal `4xx` (`401`, `403`, `400`, `404`) halts new workers immediately.

### Golden Eval & Model Selection (`v1` Frozen Prompt)

Evaluated across `36` real HKEX/KRX posts (`tests/fixtures/golden_eval_items.json`, `24 dev` items used during prompt design + `12 held_out` items sampled and labeled only after freezing `v1`), recorded in `src/hengseng_agent/extraction/golden_eval_baseline.json`:

| Model | Split | Schema Parse Rate | Direction Acc. | Off-Topic Acc. | Crowd-Price Recall | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`gemini-3.5-flash-lite`** *(Selected)* | Overall (`36`) | **100.0%** (`36/36`) | — | — | — | Deterministic schema adherence across all batches |
| `gemini-3.5-flash-lite` *(Selected)* | Dev (`24`) | **100.0%** (`24/24`) | **95.8%** (`23/24`) | **95.8%** (`23/24`) | **92.3%** (`12/13`) | Accurate Cantonese/Korean target & slang extraction |
| `gemini-3.5-flash-lite` *(Selected)* | Held-out (`12`) | **100.0%** (`12/12`) | **66.7%** (`8/12`) | **58.3%** (`7/12`) | — | Substantially weaker than `dev` (`95.8%`) after prompt freeze |
| `gemini-3-flash-preview` *(Compared)* | Overall / Dev / Held-out | 77.8% (`28/36`) | Dev `62.5%` (`15/24`) · Held-out `66.7%` (`8/12`) | Held-out `83.3%` (`10/12`) | — | `291.88s` latency; hit `503`/`length` failures (`11,091` prompt / `2,294` completion tokens) |
| `gemini-3.8-flash` *(Unavailable)* | — | N/A | — | — | — | HTTP `503 Service Unavailable` during eval |

Held-out performance (`66.7%` direction and `58.3%` off-topic accuracy on `n=12`) is materially weaker than `dev` (`95.8%`), directly motivating both the conservative `relevance_confidence >= 0.5` gate downstream and future expansion of human-labeled held-out benchmarks.

### Live Corpus Recovery & Relevance Gating (`data/hengseng.duckdb`)

Combining `1,064` `raw_posts` (`796` Naver, `219` Telegram, `49` LIHKG) and `153` `news_articles` (Exa) across `2026-11-22T21:50:40Z .. 2026-12-03T07:32:02Z` yielded **`1,217` ticker-signal rows** (`1,061` unique source items):

- **Pass 1 -> Pass 2 Recovery:** Pass 1 extracted `1,025` rows and recorded `192` `RateLimitError` failures (`177` unique source items, logged as `transient_exhausted` in `failed_extractions`). Resuming `extract-signals` over un-extracted rows recovered **`192/192`**, reaching **`1,217/1,217` (`100.0%`)** under `gemini-3.5-flash-lite` (`v1`, `329,036` prompt tokens / `130,864` completion tokens).
- **Why `relevance_confidence >= 0.5` Was Gated:** Golden-eval and corpus audits revealed significant off-topic chatter and cross-entity bleed inside multi-company Telegram broadcasts and general finance threads (`telegram` HKEX only `29.3%` relevant, `12/41`; `telegram` KRX `45.5%`, `81/178`; `lihkg` HKEX `49.0%`, `24/49`; `exa` HKEX `68.8%`, `44/64`; `exa` KRX `79.8%`, `71/89`; `naver` KRX `84.8%`, `675/796`). Setting `MIN_RELEVANCE_CONFIDENCE = 0.5` (a conservative margin above the `0.4` eval threshold) retains **`907 / 1,217` (`74.53%`)** relevant signals and excludes **`310` (`25.47%`)** off-topic/low-confidence records from feature aggregation and citations.

---

## Quantitative Methodology & Empirical Results

### Tracked Cross-Exchange Universe

`data/hengseng.duckdb` holds **`8,865` OHLCV bars** (`2,135` HKEX `1h`, `2,470` HKEX `1d`, `1,825` KRX `1h`, `2,435` KRX `1d` spanning `2024-12-02 .. 2026-12-03 UTC`), **`310` causal S/R levels**, and **`1,064` raw social posts** (`90` HKEX / `974` KRX) across the ten-stock universe:

| Exchange | Symbol | Security | Local Name | Currency | Relevant Social (`rel/raw`) | Relevant News | Weighted Sentiment | Causal Engagement (`scraped <= close`) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| HKEX | `9988.HK` | Alibaba Group | 阿里巴巴 | HKD | `25 / 64` | `12` | `+0.187` (`bullish`) | `16/64` posts · `12,022` views |
| HKEX | `1810.HK` | Xiaomi Corporation | 小米集團 | HKD | `6 / 8` | `11` | `-0.325` (`bearish`) | `8/8` posts · `4,566` views |
| HKEX | `3690.HK` | Meituan | 美團 | HKD | `3 / 6` | `9` | `+0.164` (`bullish`) | `5/6` posts · `3,301` views |
| HKEX | `0700.HK` | Tencent Holdings | 騰訊控股 | HKD | `2 / 9` | `7` | `-0.126` (`bearish`) | `9/9` posts · `1,445` views |
| HKEX | `0981.HK` | SMIC | 中芯國際 | HKD | `0 / 3` | `5` | `+0.701` (`bullish`) | `3/3` posts · `1,823` views |
| KRX | `000660.KS` | SK Hynix | SK하이닉스 | KRW | `176 / 197` | `14` | `-0.012` (`neutral`) | `197/197` posts · `749` likes · `76,569` views |
| KRX | `035420.KS` | NAVER Corporation | 네이버 | KRW | `155 / 250` | `11` | `-0.184` (`bearish`) | `250/250` posts · `891` likes · `114,986` views |
| KRX | `005930.KS` | Samsung Electronics | 삼성전자 | KRW | `147 / 209` | `15` | `+0.009` (`neutral`) | `209/209` posts · `538` likes · `77,193` views |
| KRX | `373220.KS` | LG Energy Solution | LG에너지솔루션 | KRW | `141 / 154` | `13` | `-0.295` (`bearish`) | `154/154` posts · `502` likes · `17,849` views |
| KRX | `005380.KS` | Hyundai Motor | 현대자동차 | KRW | `137 / 164` | `8` | `-0.510` (`bearish`) | `164/164` posts · `593` likes · `24,698` views |

### Cumulative Feature Architecture (`53` Features)

1. **Stage 1 — `price_tech` (`19` features):** `1h`/`2h`/`4h`/`8h`/`24h` log returns, `8h`/`24h` volatility, `14`-bar Wilder ATR%, bar range%, close-in-range, EMA `6/24` ratio, RSI-14, volume z-score, daily `1d`/`5d` returns, `20d` high/low distances, `is_hkex`, and `session_progress`.
2. **Stage 2 — `sr_enhanced` (`31` features, `+12`):** ATR- and percentage-scaled distance to causal support & resistance, level `strength`, `touches`, channel width & normalized position, and `<= 0.5 ATR` proximity flags (`near_support`, `near_resistance`).
3. **Stage 3 — `sentiment` (`47` features, `+16`):** Bar-level mean/count/bull-bear-sarcasm shares, relevance×conviction-weighted rolling sentiment (`4h`, `24h`, `72h`), `12h` exponential-decay sentiment, `24h` message volume & attention surge, social vs Exa news sentiment (`48h`) and divergence gap, and crowd price target distance (`72h`).
4. **Stage 4 — `interaction` (`53` features, `+6`):** Regime and cross-market spillover terms: `bullish_at_support`, `bearish_at_resistance`, crowd targets vs nearest resistance/support (ATR units), `exchange_peer_sent_24h` (same-exchange peer average), and `other_exchange_sent_24h` (cross-exchange HKEX <-> KRX lead/spillover signal).

### Forecasting Model, Purged Walk-Forward CV & Positioning (`modeling/models.py`)

- **Return Modeling & Scale-Aware Regularization:** Predicts next-bar log return `r_{t+1}` scaled by `TARGET_SCALE_BPS = 10,000` during `LGBMRegressor` fitting (`max_depth=3`, `num_leaves=7`, `n_estimators=60`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=1.0`, `reg_lambda=5.0`) so L1 penalties do not collapse trees on `~0.015` decimal returns. Reconstructs `P̂_{n+1} = P_t · exp(r̂_{t+1})` and `80%` prediction intervals using `Z_80 = 1.28155 · max(residual_sigma, 0.25 · vol_24h)`.
- **Purged Expanding-Window Splits (`N_FOLDS = 4`):** Enforces `target_bar_close_utc <= test_start_utc - 2h` (`PURGE_BARS = 1`, `EMBARGO_BARS = 1`) and groups cross-sections by `as_of_close_utc` so simultaneous HKEX/KRX timestamps never split across folds.
- **Volatility-Scaled Sizing & Cost Model:** Positions stay `flat` inside `±5 bps` (`DEADBAND = 0.0005`), scale as `min(1.0, |r̂| / max(vol_24h, 0.005))`, and pay `12 bps` one-way transaction costs per unit turnover.

### 4-Stage Purged Walk-Forward Ablation (`2026-12-03T14:00:00Z`)

`matched_sentiment` compares all four stages on the identical causal bar window starting at `2026-11-23T01:00:00Z` (`575` training / `290` OOS rows across `53` timestamps, ~`5` trading days), preventing pre-scrape zero-sentiment bars from introducing regime bias. Technical stages are additionally evaluated over `full_history` (`3,920` training / `1,975` OOS rows across `364` timestamps, folds starting `2026-10-22T03:30:00Z`):

| Regime | Stage | OOS Rows (`n`) | RMSE *(Zero RMSE)* | Price MAPE *(Zero MAPE)* | Dir. Acc. | Spearman IC (`p`) | Gross Sharpe | Net Sharpe (`12 bps`) | Net Return |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_history` | `price_tech` | `1,975` | `0.015728` *(`0.015410`)* | `0.9416%` *(`0.9225%`)* | `51.7%` | `-0.007` (`0.757`) | `-1.82` | `-4.74` | `-27.9%` |
| `full_history` | `sr_enhanced` | `1,975` | `0.015688` *(`0.015410`)* | `0.9400%` *(`0.9225%`)* | `52.5%` | `+0.004` (`0.864`) | `-2.52` | `-6.40` | `-33.1%` |
| `matched_sentiment` | `price_tech` | `290` | `0.014218` *(`0.013217`)* | `0.9347%` *(`0.8127%`)* | `41.0%` | `-0.138` (`0.019`) | `-8.06` | `-12.45` | `-8.3%` |
| `matched_sentiment` | `sr_enhanced` | `290` | `0.014120` *(`0.013217`)* | `0.9280%` *(`0.8127%`)* | `40.2%` | `-0.144` (`0.014`) | `-13.19` | `-19.38` | `-11.8%` |
| `matched_sentiment` | `sentiment` | `290` | `0.014264` *(`0.013217`)* | `0.9269%` *(`0.8127%`)* | `45.0%` | `-0.137` (`0.019`) | `-9.70` | `-15.09` | `-9.9%` |
| `matched_sentiment` | `interaction` | `290` | **`0.014086`** *(`0.013217`)* | **`0.9108%`** *(`0.8127%`)* | **`45.4%`** | `-0.142` (`0.016`) | `-12.38` | `-17.80` | `-9.8%` |

**Key Empirical Findings (`data/slice4_ablation.json`):**
- **No Out-of-Sample Predictive Edge (`matched_sentiment`, `n=290`):** No out-of-sample predictive edge was found in the ~5-day matched sentiment window (`n=290`): every stage trails the zero-return baseline on `RMSE` (`0.01409–0.01426` vs. `0.01322`) and `Price MAPE` (`0.91–0.93%` vs. `0.81%`), with `40.2%–45.4%` direction accuracy, `-0.14` IC, and negative net Sharpe (`-12.45` to `-19.38`) under `12 bps` hourly costs.
- **Relative Stage-4 vs. Stage-1 Delta & Split Gains:** Purely relative to Stage 1 (`price_tech`, `0.9347%` MAPE, `0.014218` RMSE, `41.0%` dir. acc.), Stage 4 (`interaction`) narrows matched-window error to `0.9108%` MAPE / `0.014086` RMSE and `45.4%` dir. acc. (`49.3%` on HKEX), with LightGBM assigning split-gain share to `other_exchange_sent_24h` (`11.73%`) and `exchange_peer_sent_24h` (`8.79%`) behind `session_progress` (`15.73%`), without overturning negative overall risk-adjusted performance.
- **Full-History Null Pooled Result & Exploratory HKEX Subgroup (`n=1,975`):** Pooled multi-month technical IC is effectively null (`-0.007`, `p = 0.757` for `price_tech`; `+0.004`, `p = 0.864` for `sr_enhanced`) with negative net Sharpe (`-4.74` / `-6.40`). An **exploratory post-hoc subgroup observation (uncorrected for multiple testing)** shows positive HKEX technical IC (`+0.078`, `p = 0.011`; `+0.095`, `p = 0.002`; `+0.68` / `-0.19` Net SR, `n=1,075`) offset by negative KRX IC (`-0.096` / `-0.082`, `n=900`) and `-32.1%` / `-36.3%` pooled max drawdown.

### Forward Verification Ledger & Live Settlement (`2026-12-04` Open Target Bars)

The `40` forecasts written ahead of the `2026-12-04` open (`10` tickers × `4` model stages, `model_version="v1"`) were reconciled against realized opening `1h` bars via `hengseng ingest-market && hengseng verify-predictions` (`40 / 40 Verified`). Ten correlated bars from a single market open are statistical noise—beating zero-return `RMSE` or posting a positive equal-weight return is **not evidence of alpha**; this scoreboard verifies the immutable forward-settlement pipeline end-to-end.

**Live 4-Stage Settlement Scoreboard (`N = 10` correlated target bars per stage; zero-return baseline `RMSE = 0.027336`, `Price MAPE = 1.7752%`):**

| Stage | Verified | Sign Acc. | Active Hits | `80%` PI Cov. | RMSE | Price MAPE | EW Gross Return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `price_tech` | `10/10` | `6/10` (`60%`) | `5/9` | `7/10` (`70%`) | `0.025281` | `1.7533%` | **`+1.155%`** |
| `sr_enhanced` | `10/10` | `6/10` (`60%`) | `5/9` | `7/10` (`70%`) | `0.025357` | `1.8094%` | `+1.052%` |
| `sentiment` | `10/10` | `5/10` (`50%`) | `4/7` | **`8/10`** (`80%`) | `0.025198` | **`1.7450%`** | `+0.909%` |
| `interaction` | `10/10` | `3/10` (`30%`) | `3/9` | `7/10` (`70%`) | **`0.024151`** | `1.7785%` | `+0.840%` |

On this single open, `sentiment` hit exact `8/10` (`80%`) interval coverage and lowest `Price MAPE` (`1.7450%`), while `interaction` posted the lowest `RMSE` (`0.024151`) despite `3/10` sign accuracy purely because squared error weights tail moves quadratically and Stage 4 captured the two largest KRX tail rallies (`000660.KS` `+6.93%` and `005930.KS` `+4.92%`) plus `9988.HK` (`-0.99%`), while its misses were smaller sub-`1%` moves inside the `80%` PI.

**Stage-4 (`interaction`) Settled Ticker Outcomes:**

| Exchange | Symbol | Target Open (UTC) | Spot (`12-03`) | `P̂_{n+1}` (`Δ`) | `80%` PI | Actual Close (`Δ`) | Signal & In-PI |
| --- | --- | --- | ---: | --- | --- | ---: | --- |
| HKEX | `0700.HK` | `2026-12-04 01:30Z` | `341.80` HKD | `342.14` (`+0.10%`) | `336.09 – 348.30` | `340.80` (`-0.29%`) | `long 0.12` · `In PI` |
| HKEX | `0981.HK` | `2026-12-04 01:30Z` | `53.25` HKD | `53.38` (`+0.25%`) | `52.44 – 54.35` | `52.95` (`-0.56%`) | `long 0.21` · `In PI` |
| HKEX | `1810.HK` | `2026-12-04 01:30Z` | `24.44` HKD | `24.57` (`+0.53%`) | `24.13 – 25.01` | `24.28` (`-0.65%`) | `long 0.47` · `In PI` |
| HKEX | `3690.HK` | `2026-12-04 01:30Z` | `64.95` HKD | `64.97` (`+0.03%`) | `63.82 – 66.14` | `64.20` (`-1.15%`) | `flat 0.00` · `In PI` |
| HKEX | `9988.HK` | `2026-12-04 01:30Z` | `86.20` HKD | `85.81` (`-0.46%`) | `84.29 – 87.35` | `85.35` (`-0.99%`) | `short 0.66` · **Hit** · `In PI` |
| KRX | `000660.KS` | `2026-12-04 00:00Z` | `1,328,000` KRW | `1,343,862` (`+1.19%`) | `1,320,105 – 1,368,047` | `1,420,000` (`+6.93%`) | `long 0.48` · **Hit** |
| KRX | `005380.KS` | `2026-12-04 00:00Z` | `280,250` KRW | `279,792` (`-0.16%`) | `274,846 – 284,828` | `285,000` (`+1.69%`) | `short 0.17` |
| KRX | `005930.KS` | `2026-12-04 00:00Z` | `199,200` KRW | `200,318` (`+0.56%`) | `196,777 – 203,923` | `209,000` (`+4.92%`) | `long 0.40` · **Hit** |
| KRX | `035420.KS` | `2026-12-04 00:00Z` | `169,600` KRW | `170,305` (`+0.42%`) | `167,295 – 173,370` | `168,300` (`-0.77%`) | `long 0.83` · `In PI` |
| KRX | `373220.KS` | `2026-12-04 00:00Z` | `326,000` KRW | `328,105` (`+0.65%`) | `322,304 – 334,010` | `324,500` (`-0.46%`) | `long 1.00` · `In PI` |

---

## Standalone Visual Report

`hengseng render-report` defaults to the **`editorial`** brief theme (`--theme editorial`, outputting `data/hengseng_report.html`, published in [`docs/report_preview.html`](docs/report_preview.html), `229,221` B; alternate `--theme bento` can also be rendered via CLI). The report renderer shares one validated payload ([`reporting/data.py`](src/hengseng_agent/reporting/data.py)), SVG primitives ([`reporting/html_common.py`](src/hengseng_agent/reporting/html_common.py)), and XSS safeguards (`html.escape`, `http(s)`-only URL filtering, `0` `<script>` tags, zero external CDNs/fonts).

> **Viewing Locally & Live Preview:** GitHub previews `.html` files as raw source code. Open the live hosted report on GitHub Pages ([`https://realnarcissus.github.io/hengseng-sentiment-agent/report_preview.html`](https://realnarcissus.github.io/hengseng-sentiment-agent/report_preview.html)), or download [`docs/report_preview.html`](docs/report_preview.html) and open it locally in any browser to switch across all 5 pure-CSS views (`Executive Brief`, `HKEX (5) & KRX (5)`, `4-Stage Ablation`, `Sentiment Drivers`, `Telemetry & Ledger`), filter exchanges (`All / HKEX / KRX`), and expand per-ticker S/R and grounded citation drawers.

- **Primary Editorial Layout (`editorial`, Default):** Persistent charcoal navigation rail (`#14181F`) over a white brief canvas featuring the 4-KPI summary strip (`Verified Open`, `Matched OOS MAPE`, `Live 80% PI Hit`, `Gated Signals`), bidirectional Stage-4 vs. realized split-capsule return chart, telemetry & audit gate list, OOS MAPE ablation progression curve, and distinct semantic trajectory colors (`#0284C7` S1, `#EA632C` R1, `#D97706` `n+1` & `80% PI`, `#6D28D9` crowd target, `#0B7A4B`/`#B91C1C` verified actual).

![Executive Brief KPIs and Matched-Window Ablation](docs/images/report_ablation.png)

![Exchange Coverage Leaderboard and Per-Ticker Intraday S/R Trajectories](docs/images/report_leaderboard.png)

---

## Repository Structure

```text
.
├── AGENTS.md                        # Multi-agent engineering & causality invariants
├── LICENSE
├── README.md
├── pyproject.toml
├── .env.example
├── docs/
│   ├── index.html                   # Meta-refresh redirect to ./report_preview.html
│   ├── report_preview.html          # Standalone Editorial HTML report (0 JS)
│   └── images/                      # README report screenshots
├── samples/                         # Raw Apify LIHKG / Naver / Telegram JSON fixtures
├── src/hengseng_agent/
│   ├── calendar.py                  # Exact HKEX & KRX exchange session calendars
│   ├── cli.py                       # `hengseng` CLI command router
│   ├── config.py                    # Pydantic settings & .env loader
│   ├── time_utils.py                # Strict UTC normalization & offset guards
│   ├── universe.py                  # 10-ticker HKEX & KRX equity definitions
│   ├── analytics/                   # Per-timestamp 3-method causal S/R engine
│   ├── extraction/                  # Schema-enforced LLM extractor & golden eval
│   ├── ingestion/                   # yfinance, Apify social, Exa news & alignment
│   ├── modeling/                    # 4-stage causal features & purged walk-forward CV
│   ├── reporting/                   # Payload builder, SVG charts, Editorial & Bento HTML
│   └── storage/                     # DuckDB TIMESTAMPTZ schema & idempotent writers
└── tests/                           # 518 offline pytest specs + live golden eval runner
```

---

## Quickstart, CLI & Testing

### Environment Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# Populate APIFY_TOKEN, EXA_API_KEY, and LLM_API_KEY in .env
```

Configuration variables (`.env` / `Settings` in `src/hengseng_agent/config.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `APIFY_TOKEN` | — | Apify API token for LIHKG, Naver, and Telegram actors |
| `EXA_API_KEY` | — | Exa news search API key |
| `LLM_API_KEY` | — | OpenAI-compatible LLM extraction endpoint key |
| `LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | OpenAI-compatible inference base URL |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Structured extraction model identifier |
| `DB_PATH` | `data/hengseng.duckdb` | DuckDB database file path |

### Reproduce End-to-End

Run the five-stage live pipeline in order after configuring `.env`:

```bash
hengseng ingest-all
hengseng extract-signals
hengseng train-predict
hengseng verify-predictions   # run after target 1h bars close
hengseng render-report
```

`data/hengseng.duckdb` is gitignored, so live re-runs query fresh market, social, and news windows from live APIs rather than replaying the snapshot captured in the tables above; `pytest` deterministically verifies all offline causality, masking, and schema invariants.

### CLI Workflows (`hengseng` or `python -m hengseng_agent.cli`)

| Command | Description |
| --- | --- |
| `hengseng ingest-market [--symbol TICKER]` | Fetch `1h` (`60d`) and `1d` (`2y`) OHLCV bars from `yfinance` with exchange-exact UTC bounds |
| `hengseng compute-sr [--interval-minutes 60\|1440] [--as-of ISO8601]` | Compute and persist 3-method causal support/resistance levels |
| `hengseng market-sync` | Run `ingest-market` followed by `compute-sr` |
| `hengseng ingest-social [--source all\|lihkg\|naver\|telegram] [--lookback-days 10]` | Scrape social threads via Apify and run multilingual ticker attribution |
| `hengseng ingest-news [--lookback-days 10]` | Query Exa news with strict UTC timestamp and midnight-placeholder filtering |
| `hengseng ingest-all [--as-of ISO8601]` | Execute market, social, news, and S/R ingestion end-to-end |
| `hengseng extract-signals [--batch-size 16] [--max-concurrency 3] [--prompt-version v1]` | Run resumable micro-batched LLM extraction on un-extracted items |
| `hengseng train-predict [--cost-bps 12] [--folds 4] [--output data/slice4_ablation.json]` | Evaluate `full_history` & `matched_sentiment` ablations and write `prediction_ledger` |
| `hengseng verify-predictions` | Reconcile pending `prediction_ledger` rows against realized `1h` closes |
| `hengseng render-report [--theme editorial\|bento] [--ablation-report PATH] [--output PATH]` | Render standalone CSS-only HTML report (`editorial` default or `bento` theme; writes `data/hengseng_report.html` by default) |
| `python -m tests.eval_extraction [--model MODEL] [--json]` | Run the `36`-item live golden evaluation (`dev` vs `held_out`) |

### Verification Suite (`pytest`)

The offline suite requires no network access or API keys and tests DuckDB schemas, UTC session calendars, Exa midnight guards, Apify/Naver/Telegram parsers, engagement snapshot masking, causal S/R, LLM batch/retry/XML-escaping logic, future-shock invariance, purged walk-forward splits, and HTML XSS sanitization:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -p no:cacheprovider -q
TZ=Asia/Seoul PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -p no:cacheprovider -q
```

---

## Production Scaling & Roadmap

1. **Asynchronous Batch Extraction APIs (`100k+` Posts/Day Backfills):** Route multi-year or non-urgent overnight backfills away from real-time `AsyncOpenAI` chat completions onto asynchronous Batch APIs (e.g., Anthropic Message Batches API or Gemini Batch API keyed deterministically on `(source, source_item_id, symbol)`), cutting inference token costs by ~`50%` and eliminating `429` throughput throttling while retaining `AsyncSentimentExtractor` for hourly close inference.
2. **Time-Indexed Engagement Snapshot Polling:** Add a longitudinal `engagement_snapshots (source, post_id, observed_at TIMESTAMPTZ, likes, views, replies)` stream at `15m–60m` intervals so engagement velocity and view acceleration become causally observable inside historical walk-forward folds instead of remaining masked at single-scrape cutoffs.
3. **Extended Walk-Forward Settlement & Turnover Calibration:** Accumulate resolved `prediction_ledger` outcomes via scheduled `verify-predictions` runs to evaluate holding-period extension (`2h–4h`), probability-calibrated deadband sizing, and regime-conditional gating between HKEX and KRX.

---

## License

Released under the [MIT License](LICENSE).
