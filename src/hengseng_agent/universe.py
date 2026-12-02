"""Asset universe and scraping configuration.

The universe is deliberately explicit: ten tickers, five per exchange, with
the local-language keywords and cashtags used to search social platforms. All
timestamps derived from these markets flow through
:mod:`hengseng_agent.time_utils`; nothing here is timezone-naive.
"""

from __future__ import annotations

from datetime import time
from enum import Enum

from pydantic import BaseModel, ConfigDict, model_validator


class ExchangeCode(str, Enum):
    HKEX = "HKEX"
    KRX = "KRX"


class SessionSpec(BaseModel):
    """A continuous trading session expressed in the exchange's local time."""

    model_config = ConfigDict(frozen=True)

    name: str
    start_local: time
    end_local: time

    @model_validator(mode="after")
    def _validate_order(self) -> SessionSpec:
        if self.start_local >= self.end_local:
            raise ValueError(
                f"Session {self.name!r} must start before it ends "
                f"({self.start_local} >= {self.end_local})."
            )
        return self


class ExchangeSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: ExchangeCode
    name: str
    timezone: str
    currency: str
    sessions: tuple[SessionSpec, ...]

    @model_validator(mode="after")
    def _validate_sessions(self) -> ExchangeSpec:
        if not self.sessions:
            raise ValueError(f"{self.code} must define at least one session.")
        return self


class AssetSpec(BaseModel):
    """A single tradable ticker and the terms used to find posts about it."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    exchange: ExchangeCode
    local_code: str
    name_en: str
    name_local: str
    cashtags: tuple[str, ...]
    keywords: tuple[str, ...]

    @model_validator(mode="after")
    def _validate_symbol(self) -> AssetSpec:
        suffix = {ExchangeCode.HKEX: ".HK", ExchangeCode.KRX: ".KS"}[self.exchange]
        if self.symbol != f"{self.local_code}{suffix}":
            raise ValueError(
                f"Symbol {self.symbol!r} does not match local code "
                f"{self.local_code!r} on {self.exchange.value} (expected suffix {suffix})."
            )
        if not self.cashtags or not self.keywords:
            raise ValueError(f"{self.symbol} must define cashtags and keywords.")
        return self


class ApifyActorConfig(BaseModel):
    """An Apify actor used as a social data source."""

    model_config = ConfigDict(frozen=True)

    source: str
    actor_id: str
    description: str
    supported_exchanges: tuple[ExchangeCode, ...]


EXCHANGES: dict[ExchangeCode, ExchangeSpec] = {
    ExchangeCode.HKEX: ExchangeSpec(
        code=ExchangeCode.HKEX,
        name="Hong Kong Exchanges",
        timezone="Asia/Hong_Kong",
        currency="HKD",
        sessions=(
            SessionSpec(name="morning", start_local=time(9, 30), end_local=time(12, 0)),
            SessionSpec(name="afternoon", start_local=time(13, 0), end_local=time(16, 0)),
        ),
    ),
    ExchangeCode.KRX: ExchangeSpec(
        code=ExchangeCode.KRX,
        name="Korea Exchange",
        timezone="Asia/Seoul",
        currency="KRW",
        sessions=(
            SessionSpec(name="continuous", start_local=time(9, 0), end_local=time(15, 30)),
        ),
    ),
}

ASSETS: tuple[AssetSpec, ...] = (
    AssetSpec(
        symbol="0700.HK",
        exchange=ExchangeCode.HKEX,
        local_code="0700",
        name_en="Tencent Holdings",
        name_local="騰訊控股",
        cashtags=("$0700.HK", "0700.HK"),
        keywords=("騰訊", "騰訊控股", "馬化騰", "Tencent", "0700", "股王", "微信", "手遊"),
    ),
    AssetSpec(
        symbol="9988.HK",
        exchange=ExchangeCode.HKEX,
        local_code="9988",
        name_en="Alibaba Group",
        name_local="阿里巴巴",
        cashtags=("$9988.HK", "9988.HK"),
        keywords=("阿里巴巴", "阿里", "巴巴", "淘寶", "天貓", "馬雲", "Alibaba", "BABA", "9988", "雲計算"),
    ),
    AssetSpec(
        symbol="3690.HK",
        exchange=ExchangeCode.HKEX,
        local_code="3690",
        name_en="Meituan",
        name_local="美團",
        cashtags=("$3690.HK", "3690.HK"),
        keywords=("美團", "美團點評", "王興", "Meituan", "3690", "外賣", "團購", "即時零售"),
    ),
    AssetSpec(
        symbol="1810.HK",
        exchange=ExchangeCode.HKEX,
        local_code="1810",
        name_en="Xiaomi Corporation",
        name_local="小米集團",
        cashtags=("$1810.HK", "1810.HK"),
        keywords=("小米", "小米集團", "雷軍", "Xiaomi", "1810", "手機", "電動車", "SU7"),
    ),
    AssetSpec(
        symbol="0981.HK",
        exchange=ExchangeCode.HKEX,
        local_code="0981",
        name_en="SMIC",
        name_local="中芯國際",
        cashtags=("$0981.HK", "0981.HK"),
        keywords=("中芯", "中芯國際", "SMIC", "0981", "芯片", "晶片", "半導體", "國產芯片"),
    ),
    AssetSpec(
        symbol="005930.KS",
        exchange=ExchangeCode.KRX,
        local_code="005930",
        name_en="Samsung Electronics",
        name_local="삼성전자",
        cashtags=("$005930.KS", "005930.KS"),
        keywords=("삼성전자", "삼성", "Samsung", "005930", "반도체", "메모리", "HBM", "파운드리"),
    ),
    AssetSpec(
        symbol="000660.KS",
        exchange=ExchangeCode.KRX,
        local_code="000660",
        name_en="SK Hynix",
        name_local="SK하이닉스",
        cashtags=("$000660.KS", "000660.KS"),
        keywords=("SK하이닉스", "하이닉스", "Hynix", "000660", "반도체", "메모리", "HBM", "D램"),
    ),
    AssetSpec(
        symbol="035420.KS",
        exchange=ExchangeCode.KRX,
        local_code="035420",
        name_en="NAVER Corporation",
        name_local="네이버",
        cashtags=("$035420.KS", "035420.KS"),
        keywords=("네이버", "NAVER", "035420", "검색", "플랫폼", "웹툰", "커머스"),
    ),
    AssetSpec(
        symbol="005380.KS",
        exchange=ExchangeCode.KRX,
        local_code="005380",
        name_en="Hyundai Motor",
        name_local="현대자동차",
        cashtags=("$005380.KS", "005380.KS"),
        keywords=("현대차", "현대자동차", "Hyundai", "005380", "자동차", "전기차", "아이오닉"),
    ),
    AssetSpec(
        symbol="373220.KS",
        exchange=ExchangeCode.KRX,
        local_code="373220",
        name_en="LG Energy Solution",
        name_local="LG에너지솔루션",
        cashtags=("$373220.KS", "373220.KS"),
        keywords=("LG에너지솔루션", "엘지에너지솔루션", "LG엔솔", "373220", "배터리", "2차전지", "전기차"),
    ),
)

ASSETS_BY_SYMBOL: dict[str, AssetSpec] = {asset.symbol: asset for asset in ASSETS}

if len(ASSETS_BY_SYMBOL) != len(ASSETS):
    raise ValueError("Duplicate ticker found in the asset universe.")

LIHKG_ACTOR_ID = "claude_code_reviewer/lihkg-scraper-en"
NAVER_ACTOR_ID = "hgservices/naver-stock-discussion-scraper"
TELEGRAM_ACTOR_ID = "automation-lab/telegram-scraper"

APIFY_ACTORS: dict[str, ApifyActorConfig] = {
    "lihkg": ApifyActorConfig(
        source="lihkg",
        actor_id=LIHKG_ACTOR_ID,
        description="LIHKG forum threads (HKEX retail sentiment)",
        supported_exchanges=(ExchangeCode.HKEX,),
    ),
    "naver": ApifyActorConfig(
        source="naver",
        actor_id=NAVER_ACTOR_ID,
        description="Naver Finance stock discussion board (KRX retail sentiment)",
        supported_exchanges=(ExchangeCode.KRX,),
    ),
    "telegram": ApifyActorConfig(
        source="telegram",
        actor_id=TELEGRAM_ACTOR_ID,
        description="Telegram channels and message history",
        supported_exchanges=(ExchangeCode.HKEX, ExchangeCode.KRX),
    ),
}


def get_exchange(code: ExchangeCode | str) -> ExchangeSpec:
    """Resolve an exchange code (enum or string) to its specification."""
    try:
        normalized = ExchangeCode(code)
    except ValueError as exc:
        raise ValueError(f"Unknown exchange code: {code!r}") from exc
    return EXCHANGES[normalized]


def assets_for_exchange(code: ExchangeCode | str) -> tuple[AssetSpec, ...]:
    """Return the assets listed on a given exchange."""
    normalized = get_exchange(code).code
    return tuple(asset for asset in ASSETS if asset.exchange is normalized)
