"""Attribution must be deterministic, boundary-safe, and multi-ticker."""

from __future__ import annotations

import pytest

from hengseng_agent.ingestion.ticker_matcher import (
    LOCAL_ALIASES,
    match_tickers,
    matched_aliases,
)


def test_multi_ticker_attribution_returns_both_symbols() -> None:
    text = "삼성전자 + SK하이닉스 개인 + 금융투자 = 125.2조 매수."
    assert match_tickers(text) == ("005930.KS", "000660.KS")


def test_hkex_multi_ticker_attribution() -> None:
    text = "騰訊、阿里巴巴、美團 三大科網股齊跌"
    assert match_tickers(text) == ("0700.HK", "9988.HK", "3690.HK")


def test_results_follow_universe_order_not_text_order() -> None:
    text = "삼성전자 얘기 먼저, 그 다음 騰訊"
    assert match_tickers(text) == ("0700.HK", "005930.KS")


@pytest.mark.parametrize(
    "code,symbol",
    [
        ("0700", "0700.HK"),
        ("9988", "9988.HK"),
        ("3690", "3690.HK"),
        ("1810", "1810.HK"),
        ("0981", "0981.HK"),
        ("005930", "005930.KS"),
        ("000660", "000660.KS"),
        ("035420", "035420.KS"),
        ("005380", "005380.KS"),
        ("373220", "373220.KS"),
        # HKEX also writes its codes zero-padded to five digits, and a Chinese
        # wire story spells them that way next to the board suffix.
        ("00700", "0700.HK"),
        ("09988", "9988.HK"),
        ("03690", "3690.HK"),
        ("01810", "1810.HK"),
        ("00981", "0981.HK"),
    ],
)
def test_local_codes_match_standalone(code: str, symbol: str) -> None:
    assert match_tickers(f"今日 {code} 走勢") == (symbol,)


def test_hkex_board_suffix_form_matches_once() -> None:
    # The five-digit, four-digit and name spellings in one headline must yield
    # one row, not three: attribution is per symbol, not per alias.
    assert match_tickers("美團-W(03690) 股價") == ("3690.HK",)
    assert match_tickers("00700 騰訊控股") == ("0700.HK",)
    assert match_tickers("09988.HK 阿里巴巴") == ("9988.HK",)


@pytest.mark.parametrize(
    "text,symbol",
    [
        # Simplified Chinese: mainland wires and Simplified rewrites of the same
        # story must attribute identically to the Traditional spelling.
        ("腾讯控股今日反弹", "0700.HK"),
        ("腾讯发布新游戏", "0700.HK"),
        ("马化腾内部讲话", "0700.HK"),
        ("美团点评外卖战", "3690.HK"),
        ("美团骑手补贴", "3690.HK"),
        ("王兴发全员信", "3690.HK"),
        ("小米集团发布新车", "1810.HK"),
        ("雷军直播带货", "1810.HK"),
        ("中芯国际扩产", "0981.HK"),
    ],
)
def test_simplified_chinese_aliases(text: str, symbol: str) -> None:
    assert match_tickers(text) == (symbol,)


@pytest.mark.parametrize(
    "text",
    [
        # A local code followed by a currency or quantity unit is an amount.
        "1810원",
        "1810 원",
        "3690萬",
        "3690億",
        "0981蚊",
        "0700元",
        "0700港元",
        "3690股",
        "1810張",
        "1810手",
        "3690%",
        "005930만원",
        "005930억",
        "005930조",
        "005930달러",
        "005930엔",
        "005930위안",
    ],
)
def test_local_code_followed_by_a_quantity_unit_is_not_a_ticker(text: str) -> None:
    assert match_tickers(text) == ()


def test_suffix_guard_does_not_swallow_a_genuine_mention() -> None:
    # The guard only looks at the character immediately after the code.
    assert match_tickers("1810 小米集團 新車") == ("1810.HK",)
    assert match_tickers("1810.HK") == ("1810.HK",)
    assert match_tickers("($1810) 小米") == ("1810.HK",)
    assert match_tickers("1810원 이지만 1810 小米도 언급") == ("1810.HK",)


def test_subway_station_is_not_samsung_electronics() -> None:
    assert match_tickers("삼전역 3번 출구") == ()
    assert match_tickers("삼전 신고가") == ("005930.KS",)


def test_digit_boundaries_reject_code_inside_a_longer_number() -> None:
    # Regression for the ``0981`` / ``981`` false positive: the digits appear
    # inside a date-like token and must not be attributed to SMIC.
    assert match_tickers("2026-09812") == ()
    assert match_tickers("10981") == ()
    assert match_tickers("09810") == ()
    assert match_tickers("price=09812.5") == ()
    # ... while the standalone code still matches.
    assert match_tickers("2026-09812 以及 0981 中芯國際") == ("0981.HK",)


def test_numeric_boundaries_do_not_break_cashtags() -> None:
    assert match_tickers("$0700.HK and 9988.HK") == ("0700.HK", "9988.HK")


@pytest.mark.parametrize(
    "text,symbol",
    [
        ("騰訊控股今日反彈", "0700.HK"),
        ("馬化騰講話", "0700.HK"),
        ("阿里巴巴業績", "9988.HK"),
        ("阿里減持", "9988.HK"),
        ("美團點評外賣戰", "3690.HK"),
        ("小米集團發布新車", "1810.HK"),
        ("中芯國際擴產", "0981.HK"),
        ("中芯受惠國產芯片", "0981.HK"),
        ("삼성전자 실적 발표", "005930.KS"),
        ("삼전 또 신고가", "005930.KS"),
        ("SK하이닉스 HBM 수주", "000660.KS"),
        ("하이닉스 주가", "000660.KS"),
        ("네이버 커머스", "035420.KS"),
        ("현대차 판매량", "005380.KS"),
        ("현대자동차 노조", "005380.KS"),
        ("LG에너지솔루션 수주", "373220.KS"),
        ("LG엔솔 2차전지", "373220.KS"),
        ("엘지엔솔 실적", "373220.KS"),
        ("Tencent Holdings reports", "0700.HK"),
        ("Samsung Electronics guidance", "005930.KS"),
        ("SK Hynix capacity", "000660.KS"),
    ],
)
def test_names_and_aliases(text: str, symbol: str) -> None:
    assert match_tickers(text) == (symbol,)


def test_longest_alias_wins_and_is_reported_once() -> None:
    aliases = matched_aliases("阿里巴巴")
    assert aliases == {"9988.HK": ("阿里巴巴",)}


def test_sector_vocabulary_is_not_attributed() -> None:
    # Generic industry words drive search queries, not attribution: matching
    # them would tag every semiconductor post with two tickers.
    assert match_tickers("半導體 芯片 記憶體 需求回升") == ()
    assert match_tickers("반도체 배터리 전기차 업황") == ()


def test_group_names_are_not_attributed() -> None:
    # Samsung SDI / Hyundai Mobis are outside the universe; a bare group name
    # must not silently attribute their news to the tracked listing.
    assert match_tickers("Samsung SDI and Hyundai Mobis earnings") == ()
    assert match_tickers("현대차증권 리포트") == ()


def test_prefix_of_unrelated_place_is_rejected() -> None:
    assert match_tickers("阿里山看日出") == ()
    assert match_tickers("阿里巴巴財報") == ("9988.HK",)


def test_scope_limits_candidates() -> None:
    text = "騰訊 與 삼성전자"
    assert match_tickers(text, symbols=["0700.HK"]) == ("0700.HK",)
    assert match_tickers(text, symbols=["005930.KS"]) == ("005930.KS",)


def test_scope_rejects_unknown_symbols() -> None:
    with pytest.raises(ValueError, match="Unknown ticker"):
        match_tickers("騰訊", symbols=["0700.HK", "9999.HK"])


def test_blank_input_returns_empty_tuple() -> None:
    assert match_tickers(None) == ()
    assert match_tickers("") == ()
    assert match_tickers("   \n ") == ()


def test_non_string_input_is_rejected() -> None:
    with pytest.raises(TypeError):
        match_tickers(123)  # type: ignore[arg-type]


def test_every_universe_ticker_has_a_name_verified_by_its_own_english_name() -> None:
    # Guard against a typo in LOCAL_ALIASES silently removing a ticker's alias.
    for symbol, aliases in LOCAL_ALIASES.items():
        assert aliases, symbol
        for alias in aliases:
            assert symbol in match_tickers(alias)
