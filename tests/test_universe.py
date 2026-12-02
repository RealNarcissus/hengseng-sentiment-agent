"""Asset universe and Apify actor configuration."""

from __future__ import annotations

from datetime import time

from hengseng_agent.universe import (
    APIFY_ACTORS,
    ASSETS,
    ASSETS_BY_SYMBOL,
    EXCHANGES,
    LIHKG_ACTOR_ID,
    NAVER_ACTOR_ID,
    TELEGRAM_ACTOR_ID,
    ExchangeCode,
    assets_for_exchange,
)

EXPECTED_HKEX = {"0700.HK", "9988.HK", "3690.HK", "1810.HK", "0981.HK"}
EXPECTED_KRX = {"005930.KS", "000660.KS", "035420.KS", "005380.KS", "373220.KS"}


def test_exactly_ten_assets_split_five_five() -> None:
    assert len(ASSETS) == 10
    assert {asset.symbol for asset in assets_for_exchange(ExchangeCode.HKEX)} == EXPECTED_HKEX
    assert {asset.symbol for asset in assets_for_exchange(ExchangeCode.KRX)} == EXPECTED_KRX


def test_symbols_and_local_codes_are_unique_and_consistent() -> None:
    symbols = [asset.symbol for asset in ASSETS]
    assert len(symbols) == len(set(symbols))
    assert set(symbols) == EXPECTED_HKEX | EXPECTED_KRX
    assert set(ASSETS_BY_SYMBOL) == set(symbols)

    for asset in ASSETS:
        suffix = ".HK" if asset.exchange is ExchangeCode.HKEX else ".KS"
        assert asset.symbol == f"{asset.local_code}{suffix}"
        assert asset.cashtags
        assert f"${asset.symbol}" in asset.cashtags
        assert asset.keywords
        # Local-language keywords exist alongside English terms.
        assert any(ord(char) > 127 for char in "".join(asset.keywords))


def test_exchange_specs() -> None:
    hkex = EXCHANGES[ExchangeCode.HKEX]
    assert hkex.timezone == "Asia/Hong_Kong"
    assert hkex.currency == "HKD"
    assert [(s.name, s.start_local, s.end_local) for s in hkex.sessions] == [
        ("morning", time(9, 30), time(12, 0)),
        ("afternoon", time(13, 0), time(16, 0)),
    ]

    krx = EXCHANGES[ExchangeCode.KRX]
    assert krx.timezone == "Asia/Seoul"
    assert krx.currency == "KRW"
    assert [(s.name, s.start_local, s.end_local) for s in krx.sessions] == [
        ("continuous", time(9, 0), time(15, 30)),
    ]


def test_known_local_keywords() -> None:
    assert "騰訊" in ASSETS_BY_SYMBOL["0700.HK"].keywords
    assert "阿里巴巴" in ASSETS_BY_SYMBOL["9988.HK"].keywords
    assert "삼성전자" in ASSETS_BY_SYMBOL["005930.KS"].keywords
    assert "LG에너지솔루션" in ASSETS_BY_SYMBOL["373220.KS"].keywords


def test_apify_actor_ids_are_the_confirmed_ones() -> None:
    assert LIHKG_ACTOR_ID == "claude_code_reviewer/lihkg-scraper-en"
    assert NAVER_ACTOR_ID == "hgservices/naver-stock-discussion-scraper"
    assert TELEGRAM_ACTOR_ID == "automation-lab/telegram-scraper"
    assert APIFY_ACTORS["lihkg"].actor_id == LIHKG_ACTOR_ID
    assert APIFY_ACTORS["naver"].actor_id == NAVER_ACTOR_ID
    assert APIFY_ACTORS["telegram"].actor_id == TELEGRAM_ACTOR_ID
    assert APIFY_ACTORS["lihkg"].supported_exchanges == (ExchangeCode.HKEX,)
    assert APIFY_ACTORS["naver"].supported_exchanges == (ExchangeCode.KRX,)
