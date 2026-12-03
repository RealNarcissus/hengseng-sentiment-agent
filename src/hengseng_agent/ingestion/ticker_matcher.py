"""Deterministic, boundary-safe attribution of free text to universe tickers.

A single post can mention several tickers ("삼성전자 + SK하이닉스", "騰訊、阿里巴巴"),
and both ``raw_posts`` and ``news_articles`` key on ``(item_id, symbol)``, so
attribution returns **every** universe ticker found in the text rather than
picking one winner.

Two classes of match are supported, each with its own guard:

* **Numeric local codes** (``0700``, ``00700``, ``9988``, ``0981``, ``005930``,
  ...) use ``(?<![0-9])code(?![0-9])``. Without the digit boundaries a price, a
  date, or a URL such as ``2026-09812`` would false-match the HKEX code ``0981``.
  A digit boundary alone is not enough in Chinese and Korean, where the code is
  routinely followed by a *quantity* unit: ``1810원`` (1,810 won), ``3690萬``
  (3,690 ten-thousands) and ``0981股`` (981 shares) are amounts, not tickers. The
  code must therefore not be immediately followed by a currency/quantity suffix
  (see :data:`CODE_SUFFIX_GUARD`). ``0700港股`` ("0700, a Hong Kong stock") still
  matches, because the character after the code is ``港``, not ``股``.
* **Names and aliases** (``騰訊``, ``腾讯``, ``阿里巴巴``, ``美团-W``, ``삼성전자``,
  ``SK하이닉스``, ...) use ASCII word boundaries for Latin spellings and a
  literal match for CJK and Hangul, where Unicode word boundaries are unreliable.
  Both Traditional (``騰訊``, ``美團``) and Simplified (``腾讯``, ``美团``)
  spellings are listed, because LIHKG writes Traditional while mainland wires
  and Simplified-to-Traditional-unaware scrapers write Simplified.

Deliberately **not** matched: generic industry vocabulary from
:data:`hengseng_agent.universe.ASSETS` (``半導體``, ``반도체``, ``배터리``,
``芯片``, ``電動車``, ...) and corporate-group names (``삼성``, ``Hyundai``,
``Samsung``). Those terms would attribute every semiconductor or battery post in
the corpus to two or more tickers at once, which quietly poisons sentiment
aggregation. :data:`LOCAL_ALIASES` below is the single source of truth for name
matching; add an entry there (with a guard if needed) rather than widening the
sector keywords.

Matching is greedy longest-alias-first inside one compiled alternation, so
``阿里巴巴`` shadows ``阿里`` and ``SK하이닉스`` shadows ``하이닉스`` at the same
position. The returned tuple follows :data:`hengseng_agent.universe.ASSETS`
order, which keeps persisted row order stable across runs.

Group subsidiaries that are not in the universe (``阿里健康``, ``阿里影業``,
``삼성SDI``) resolve to their parent listing when the alias itself appears
(``阿里``), and stay unattributed when only the group name appears. That is the
intended behaviour: the tracked ticker is the parent company.
"""

from __future__ import annotations

import re
from collections.abc import Collection

from ..universe import ASSETS, ASSETS_BY_SYMBOL

__all__ = ["CODE_SUFFIX_GUARD", "LOCAL_ALIASES", "match_tickers", "matched_aliases"]


#: Suffixes that turn a bare local code into an amount rather than a ticker
#: reference. Baked into every numeric alias pattern as a negative lookahead.
#: Korean units are allowed a space before them because "1,810 원" is the normal
#: Korean spacing; the CJK ones are glued in practice ("1810蚊", "3690萬"), and
#: allowing a space there would swallow real words such as "0700 元氣大傷".
#: Korean: ``원`` won, ``달러`` dollar, ``엔`` yen, ``위안`` yuan, ``만``/``억``/``조``
#: magnitude units. Chinese: ``萬``/``億`` magnitude units, ``蚊`` Cantonese
#: "dollar", ``元``/``港元`` currency, ``股``/``張``/``手`` share/lot quantifiers.
CODE_SUFFIX_GUARD = (
    r"(?![0-9]"
    r"|\s*(?:원|달러|엔|위안|만|억|조)"
    r"|萬|億|蚊|港元|股|張|手|元|%)"
)


#: Curated name/alias vocabulary per ticker. Kept separate from
#: :attr:`AssetSpec.keywords` on purpose: keywords drive search queries, aliases
#: drive attribution, and conflating them makes every sector post match.
LOCAL_ALIASES: dict[str, tuple[str, ...]] = {
    "0700.HK": (
        "騰訊控股",
        "腾讯控股",
        "騰訊",
        "腾讯",
        "馬化騰",
        "马化腾",
        "00700",
        "Tencent",
    ),
    "9988.HK": ("阿里巴巴", "阿里", "馬雲", "马云", "09988", "Alibaba", "BABA"),
    "3690.HK": (
        "美團點評",
        "美团点评",
        "美團",
        "美团",
        "王興",
        "王兴",
        "03690",
        "Meituan",
    ),
    "1810.HK": (
        "小米集團",
        "小米集团",
        "小米",
        "雷軍",
        "雷军",
        "01810",
        "Xiaomi",
    ),
    "0981.HK": ("中芯國際", "中芯国际", "中芯", "00981", "SMIC"),
    "005930.KS": ("삼성전자", "삼전", "Samsung Electronics"),
    "000660.KS": ("SK하이닉스", "하이닉스", "SK Hynix", "Hynix"),
    "035420.KS": ("네이버", "Naver", "NAVER"),
    "005380.KS": ("현대자동차", "현대차", "Hyundai Motor"),
    "373220.KS": (
        "LG에너지솔루션",
        "엘지에너지솔루션",
        "LG엔솔",
        "엘지엔솔",
        "LG Energy Solution",
    ),
}

#: Optional suffix guards for aliases that are also prefixes of unrelated
#: companies, places or words (``阿里山`` is a mountain, ``현대차증권`` a different
#: listed company, ``삼전역`` a subway station). The guard is appended to the
#: alias inside the alternation.
_ALIAS_GUARDS: dict[str, str] = {
    "阿里": "(?!山)",
    "현대차": "(?!증권)",
    "삼전": "(?!역)",
}

_ASCII_LETTER = re.compile(r"[A-Za-z]")


def _alias_pattern(alias: str) -> str:
    """Render one alias as a boundary-guarded regex fragment."""
    guard = _ALIAS_GUARDS.get(alias, "")
    if alias.isdigit():
        return rf"(?<![0-9]){alias}{CODE_SUFFIX_GUARD}"
    if _ASCII_LETTER.search(alias):
        body = r"\s+".join(re.escape(part) for part in alias.split())
        return rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9]){guard}"
    return f"{re.escape(alias)}{guard}"


def _build_matcher() -> tuple[re.Pattern[str], dict[str, str], dict[str, str]]:
    """Compile the alternation, longest alias first, plus group lookups."""
    entries: list[tuple[str, str]] = []
    seen: dict[str, str] = {}
    for asset in ASSETS:
        aliases = {
            asset.local_code,
            asset.name_en,
            asset.name_local,
            *LOCAL_ALIASES.get(asset.symbol, ()),
        }
        for alias in aliases:
            owner = seen.get(alias)
            if owner is not None and owner != asset.symbol:
                raise ValueError(
                    f"Alias {alias!r} is claimed by both {owner} and {asset.symbol}; "
                    "attribution must be unambiguous."
                )
            if owner is not None:
                continue
            seen[alias] = asset.symbol
            entries.append((alias, asset.symbol))

    entries.sort(key=lambda item: (-len(item[0]), item[0]))
    parts: list[str] = []
    group_symbols: dict[str, str] = {}
    group_aliases: dict[str, str] = {}
    for index, (alias, symbol) in enumerate(entries):
        group = f"t{index}"
        group_symbols[group] = symbol
        group_aliases[group] = alias
        parts.append(f"(?P<{group}>{_alias_pattern(alias)})")
    return re.compile("|".join(parts), re.IGNORECASE), group_symbols, group_aliases


_TICKER_PATTERN, _GROUP_SYMBOLS, _GROUP_ALIASES = _build_matcher()

_UNIVERSE_ORDER: dict[str, int] = {
    asset.symbol: index for index, asset in enumerate(ASSETS)
}


def _resolve_scope(symbols: Collection[str] | None) -> frozenset[str] | None:
    if symbols is None:
        return None
    scope = frozenset(symbols)
    unknown = sorted(scope - ASSETS_BY_SYMBOL.keys())
    if unknown:
        raise ValueError(
            f"Unknown ticker(s) {unknown}; not in the HengSeng universe."
        )
    return scope


def _scan(
    text: str | None, scope: frozenset[str] | None
) -> dict[str, list[str]]:
    if text is None:
        return {}
    if not isinstance(text, str):
        raise TypeError(f"text must be a string or None, got {type(text).__name__}.")
    if not text:
        return {}

    matches: dict[str, list[str]] = {}
    for match in _TICKER_PATTERN.finditer(text):
        group = match.lastgroup
        assert group is not None  # every alternative is a named group
        symbol = _GROUP_SYMBOLS[group]
        if scope is not None and symbol not in scope:
            continue
        alias = _GROUP_ALIASES[group]
        aliases = matches.setdefault(symbol, [])
        if alias not in aliases:
            aliases.append(alias)
    return matches


def match_tickers(
    text: str | None, *, symbols: Collection[str] | None = None
) -> tuple[str, ...]:
    """Return every universe symbol mentioned in ``text``.

    ``symbols`` limits the candidate set (e.g. only HKEX tickers for LIHKG).
    Unknown symbols raise ``ValueError`` instead of being ignored. The result is
    ordered by the :data:`~hengseng_agent.universe.ASSETS` declaration order and
    is empty for ``None``/blank text.
    """
    scope = _resolve_scope(symbols)
    found = _scan(text, scope)
    return tuple(sorted(found, key=lambda symbol: _UNIVERSE_ORDER[symbol]))


def matched_aliases(
    text: str | None, *, symbols: Collection[str] | None = None
) -> dict[str, tuple[str, ...]]:
    """Return ``{symbol: (alias, ...)}`` for debugging attribution decisions.

    Same matching rules as :func:`match_tickers`; used by ingestion logging so a
    surprising attribution can be traced to the exact alias that fired.
    """
    scope = _resolve_scope(symbols)
    found = _scan(text, scope)
    return {
        symbol: tuple(aliases)
        for symbol, aliases in sorted(
            found.items(), key=lambda item: _UNIVERSE_ORDER[item[0]]
        )
    }
