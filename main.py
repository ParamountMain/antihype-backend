from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import string
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal, Optional

import httpx
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel

# Подгружаем переменные из .env
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "change-me-admin-key")
CODE_SIGN_SECRET = os.getenv("CODE_SIGN_SECRET", "antihype-dynamic-secret")

app = FastAPI(title="AntiHype API", version="0.7.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Tone = Literal["cynic", "trader", "brief"]
RadarFilter = Literal["all", "quiet_panic", "overheated_consensus"]
MarketKey = Literal["ru_stocks", "bonds_deposits", "crypto"]

MARKET_LABELS: dict[MarketKey, str] = {
    "ru_stocks": "Акции РФ (Мосбиржа)",
    "bonds_deposits": "Облигации и вклады",
    "crypto": "Криптовалюты",
}

DEFAULT_MARKETS: list[MarketKey] = ["ru_stocks", "bonds_deposits"]
PREFS_FILE = Path(__file__).parent / "user_prefs.json"
CODES_FILE = Path(__file__).parent / "pro_codes.json"


class PulseResponse(BaseModel):
    tone: Tone
    headline: str = "Главное за сегодня"
    bullets: list[str]
    source: str = "fallback"
    updated_at: int = 0


class IdeaItem(BaseModel):
    ticker: str
    name: str
    side: Literal["buy", "avoid", "watch"]
    thesis: str
    risk: str


class RadarSignal(BaseModel):
    ticker: str
    name: str
    category: Literal["quiet_panic", "overheated_consensus"]
    summary: str


class UserPreferences(BaseModel):
    user_id: str = "guest"
    username: Optional[str] = None
    markets: list[MarketKey] = DEFAULT_MARKETS
    briefing_enabled: bool = True
    briefing_time: str = "09:30"
    default_tone: Tone = "brief"
    pro_enabled: bool = False


class ProToggleRequest(BaseModel):
    enabled: bool = True
    username: Optional[str] = None


class AdminCreateCodeRequest(BaseModel):
    custom_code: Optional[str] = None
    max_uses: int = 1
    ttl_seconds: int = 86400  # 24 часа по умолчанию
    note: Optional[str] = None


class RedeemCodeRequest(BaseModel):
    user_id: str
    code: str
    username: Optional[str] = None


def verify_admin(x_admin_key: Optional[str]) -> None:
    if not x_admin_key or not hmac.compare_digest(x_admin_key, ADMIN_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid admin key")


def build_complex_code() -> str:
    alphabet = string.ascii_uppercase + string.digits
    part_a = "".join(secrets.choice(alphabet) for _ in range(4))
    part_b = "".join(secrets.choice(alphabet) for _ in range(4))
    nonce = secrets.token_hex(2).upper()
    sig = hmac.new(
        CODE_SIGN_SECRET.encode("utf-8"),
        f"{part_a}-{part_b}-{nonce}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:3].upper()
    return f"AHP-{part_a}-{part_b}-{nonce}{sig}"


def load_json_dict(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_json_dict(path: Path, data: dict) -> None:
    try:
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as e:
        print(f"[JSON save error {path.name}] {e}")


def load_all_prefs() -> dict[str, dict]:
    return load_json_dict(PREFS_FILE)


def save_user_prefs(prefs: UserPreferences) -> None:
    data = load_all_prefs()
    data[prefs.user_id] = prefs.model_dump()
    save_json_dict(PREFS_FILE, data)


def load_all_codes() -> dict[str, dict]:
    return load_json_dict(CODES_FILE)


def save_all_codes(codes: dict[str, dict]) -> None:
    save_json_dict(CODES_FILE, codes)


FALLBACK_DIGEST = {
    "pulse": {
        "cynic": [
            "ЦБ снова намекнул, что дешевых денег не будет — оптимисты в закредитованных компаниях грустят.",
            "Экспорт прибавил +2.4%, но логистика съедает маржу быстрее, чем растут отчеты.",
        ],
        "trader": [
            "Ставку держат жесткой — кэш и фонды ликвидности пока спокойнее плечей.",
            "Экспортеры бодрятся (+2.4%), но в перегретые бумаги на хаях лучше не залетать.",
        ],
        "brief": [
            "Жесткая ДКП сохраняется.",
            "Экспорт: +2.4% за период.",
            "Повышенная волатильность в сырьевом секторе.",
        ],
    },
    "ideas": [
        {
            "ticker": "CASH",
            "name": "Фонды денежного рынка",
            "side": "buy",
            "thesis": "Высокая доходность при минимальной волатильности на фоне жесткой ставки.",
            "risk": "Снижение доходности при неожиданном смягчении риторики регулятора.",
        },
        {
            "ticker": "HYPE",
            "name": "Перегретый консенсус-актив",
            "side": "avoid",
            "thesis": "В цене уже заложены идеальные сценарии, тогда как маржинальность под давлением.",
            "risk": "Резкая переоценка вниз при любом слабом квартальном отчете.",
        },
    ],
    "radar": [
        {
            "ticker": "SBER",
            "name": "Сбер / Банковский сектор",
            "category": "overheated_consensus",
            "summary": "Все ждут стабильно высоких результатов — любые признаки замедления кредитования будут бить по ожиданиям.",
        },
        {
            "ticker": "PLZL",
            "name": "Золотодобытчики",
            "category": "quiet_panic",
            "summary": "Котировки нервничают на фоне колебаний цен и издержек, хотя фундаментальная поддержка остается.",
        },
    ],
}

CACHE: dict[tuple[str, ...], dict] = {}
CACHE_TTL = 900  # 15 минут кэша

RSS_FEEDS = [
    ("ЦБ РФ", "https://www.cbr.ru/rss/eventrss"),
    ("РБК Финансы", "https://rssexport.rbc.ru/rbcnews/news/30/full.rss"),
    ("РБК Экономика", "https://rssexport.rbc.ru/rbcnews/news/20/full.rss"),
]

FINANCE_KEYWORDS = (
    "цб", "банк", "ставк", "инфляц", "рубл", "доллар", "юан", "валют",
    "бирж", "мосбирж", "акци", "облигац", "офз", "дивиденд", "отчет",
    "выручк", "прибыл", "долг", "кредит", "ипотек", "вклад", "депозит",
    "нефт", "газ", "золот", "металл", "экспорт", "импорт", "бюджет",
    "минфин", "налог", "санкц", "ввп", "рынок", "инвест", "фонд",
    "крипт", "биткоин", "ipo", "котировк", "индекс", "тариф", "сектор",
)

NOISE_KEYWORDS = (
    "футбол", "хокке", "матч", "олимпиад", "актер", "певец", "фильм",
    "сериал", "погод", "синоптик", "дтп", "авари", "убийств", "суд приговор",
    "шоу-бизнес", "рецепт", "гороскоп",
)


def normalize_markets(markets: Optional[list[MarketKey]]) -> tuple[MarketKey, ...]:
    if not markets:
        return tuple(DEFAULT_MARKETS)
    seen: list[MarketKey] = []
    for m in markets:
        if m in MARKET_LABELS and m not in seen:
            seen.append(m)
    return tuple(seen) if seen else tuple(DEFAULT_MARKETS)


def is_market_relevant(title: str) -> bool:
    low = title.lower()
    if any(bad in low for bad in NOISE_KEYWORDS):
        return False
    return any(good in low for good in FINANCE_KEYWORDS)


def fetch_fresh_headlines(per_feed: int = 5, max_total: int = 14) -> list[str]:
    headlines: list[str] = []
    seen: set[str] = set()

    with httpx.Client(timeout=6.0, follow_redirects=True) as client:
        for label, url in RSS_FEEDS:
            added_from_feed = 0
            try:
                resp = client.get(url)
                if resp.status_code != 200:
                    continue
                root = ET.fromstring(resp.text)
                for item in root.findall(".//item/title"):
                    if not item.text:
                        continue
                    title = item.text.strip()
                    if title in seen:
                        continue
                    if label != "ЦБ РФ" and not is_market_relevant(title):
                        continue
                    seen.add(title)
                    headlines.append(f"[{label}] {title}")
                    added_from_feed += 1
                    if added_from_feed >= per_feed or len(headlines) >= max_total:
                        break
            except Exception:
                continue
            if len(headlines) >= max_total:
                break

    return headlines


def generate_market_digest(
    markets: Optional[list[MarketKey]] = None,
    force_refresh: bool = False,
) -> tuple[dict, str, int]:
    norm_markets = normalize_markets(markets)
    now = time.time()
    cached = CACHE.get(norm_markets)

    if not force_refresh and cached and (now - cached["ts"] < CACHE_TTL):
        return cached["data"], cached["source"], int(cached["ts"])

    if not LLM_API_KEY:
        return FALLBACK_DIGEST, "fallback (no API key)", int(now)

    headlines = fetch_fresh_headlines()
    news_block = (
        "\n".join(f"- {h}" for h in headlines)
        if headlines
        else "Свежих RSS-заголовков нет, опирайся на общую макроэкономическую повестку РФ."
    )
    markets_text = ", ".join(MARKET_LABELS[m] for m in norm_markets)

    prompt = f"""Ты — редактор финансового анти-хайп дайджеста для частных инвесторов.
Приоритетные рынки пользователя: {markets_text}.
На основе свежих рыночных и макроэкономических новостей ниже сформируй краткую аналитику строго в формате JSON без markdown-обертки.
Учитывай выбранные пользователем рынки при подборе акцентов, идей и сигналов радара. Игнорируй нефинансовый шум.

Новости:
{news_block}

Верни JSON строго следующей структуры:
{{
  "pulse": {{
    "cynic": ["2-3 тезиса в стиле циничного скептичного аналитика"],
    "trader": ["2-3 тезиса на понятном языке практика-трейдера"],
    "brief": ["3 коротких факта для чтения за 15 секунд"]
  }},
  "ideas": [
    {{
      "ticker": "ТИКЕР",
      "name": "Название актива или сектора",
      "side": "buy | avoid | watch",
      "thesis": "Суть идеи в 1-2 предложениях",
      "risk": "Главный риск в 1 предложении"
    }}
  ],
  "radar": [
    {{
      "ticker": "ТИКЕР",
      "name": "Название",
      "category": "quiet_panic | overheated_consensus",
      "summary": "Почему здесь перегрев ожиданий или необоснованная паника"
    }}
  ]
}}
Сделай 2-3 идеи в ideas и 2-3 сигнала в radar. Пиши по-русски, емко и без воды."""

    try:
        client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
        completion = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            response_format={"type": "json_object"},
        )
        raw = completion.choices[0].message.content or "{}"
        parsed = json.loads(raw)
        if "pulse" in parsed and "ideas" in parsed and "radar" in parsed:
            source = f"llm:{LLM_MODEL}"
            CACHE[norm_markets] = {"ts": now, "data": parsed, "source": source}
            return parsed, source, int(now)
    except Exception as e:
        print(f"[LLM fallback] {e}")

    return FALLBACK_DIGEST, "fallback (llm error)", int(now)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_configured": bool(LLM_API_KEY),
        "model": LLM_MODEL,
    }


@app.get("/api/preferences")
def list_all_preferences():
    all_prefs = load_all_prefs()
    users = []
    for uid, raw in all_prefs.items():
        if isinstance(raw, dict):
            item = dict(raw)
            item.setdefault("user_id", uid)
            users.append(item)
    return {"users": users}


@app.post("/api/preferences")
def update_preferences(prefs: UserPreferences):
    save_user_prefs(prefs)
    return {"status": "saved", "preferences": prefs}


@app.post("/api/preferences/{user_id}/briefing-sent")
def mark_briefing_sent(user_id: str, payload: dict):
    all_prefs = load_all_prefs()
    current_raw = dict(all_prefs.get(user_id, {"user_id": user_id}))
    current_raw["user_id"] = user_id
    sent_date = payload.get("sent_date")
    if sent_date:
        current_raw["last_briefing_date"] = sent_date
    try:
        prefs = UserPreferences(**current_raw)
        save_user_prefs(prefs)
    except Exception:
        all_prefs[user_id] = current_raw
        import json
        (Path(__file__).parent / "user_prefs.json").write_text(
            json.dumps(all_prefs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return {"status": "ok", "user_id": user_id, "last_briefing_date": sent_date}


@app.get("/api/preferences/{user_id}")
def get_preferences(user_id: str):
    all_prefs = load_all_prefs()
    if user_id in all_prefs:
        return all_prefs[user_id]
    return UserPreferences(user_id=user_id).model_dump()


@app.post("/api/preferences/{user_id}/pro")
def set_user_pro(user_id: str, payload: ProToggleRequest):
    all_prefs = load_all_prefs()
    current_raw = all_prefs.get(user_id, {"user_id": user_id})
    current_raw["user_id"] = user_id
    current_raw["pro_enabled"] = payload.enabled
    if payload.username:
        current_raw["username"] = payload.username
    prefs = UserPreferences(**current_raw)
    save_user_prefs(prefs)
    return {"status": "saved", "preferences": prefs}


@app.post("/api/admin/pro-codes")
def admin_create_pro_code(
    payload: AdminCreateCodeRequest,
    x_admin_key: Optional[str] = Header(None),
):
    verify_admin(x_admin_key)
    now = int(time.time())
    code = (payload.custom_code or build_complex_code()).strip().upper()
    if len(code) < 6:
        raise HTTPException(status_code=400, detail="Code must be at least 6 chars")

    codes = load_all_codes()
    codes[code] = {
        "code": code,
        "created_at": now,
        "expires_at": now + max(60, payload.ttl_seconds),
        "max_uses": max(1, payload.max_uses),
        "used_count": 0,
        "used_by": [],
        "active": True,
        "note": payload.note or "",
    }
    save_all_codes(codes)
    return {"status": "created", "code_info": codes[code]}


@app.get("/api/admin/pro-codes")
def admin_list_pro_codes(x_admin_key: Optional[str] = Header(None)):
    verify_admin(x_admin_key)
    return {"codes": list(load_all_codes().values())}


@app.post("/api/pro/redeem")
def redeem_pro_code(payload: RedeemCodeRequest):
    code = payload.code.strip().upper()
    now = int(time.time())
    codes = load_all_codes()
    entry = codes.get(code)

    if not entry or not entry.get("active", True):
        raise HTTPException(status_code=404, detail="Code not found or inactive")
    if now > int(entry.get("expires_at", 0)):
        entry["active"] = False
        save_all_codes(codes)
        raise HTTPException(status_code=400, detail="Code expired")
    if int(entry.get("used_count", 0)) >= int(entry.get("max_uses", 1)):
        entry["active"] = False
        save_all_codes(codes)
        raise HTTPException(status_code=400, detail="Code usage limit reached")

    entry["used_count"] = int(entry.get("used_count", 0)) + 1
    used_by = entry.setdefault("used_by", [])
    if payload.user_id not in used_by:
        used_by.append(payload.user_id)
    if entry["used_count"] >= int(entry.get("max_uses", 1)):
        entry["active"] = False
    save_all_codes(codes)

    all_prefs = load_all_prefs()
    current_raw = all_prefs.get(payload.user_id, {"user_id": payload.user_id})
    current_raw["user_id"] = payload.user_id
    current_raw["pro_enabled"] = True
    if payload.username:
        current_raw["username"] = payload.username
    prefs = UserPreferences(**current_raw)
    save_user_prefs(prefs)

    return {"status": "activated", "pro_enabled": True, "preferences": prefs}


@app.get("/api/digest/formatted")
def get_formatted_digest(
    tone: Tone = Query("brief"),
    markets: Optional[list[MarketKey]] = Query(None),
):
    data, source, updated_at = generate_market_digest(markets=markets)
    bullets = data["pulse"].get(tone) or FALLBACK_DIGEST["pulse"][tone]
    lines = ["📊 AntiHype • Утренний брифинг", ""]
    lines.extend(f"• {b}" for b in bullets)
    if data.get("radar"):
        top_radar = data["radar"][0]
        lines.extend(
            [
                "",
                f"🎯 Анти-хайп сигнал: {top_radar.get('ticker')} — {top_radar.get('summary')}",
            ]
        )
    return {
        "text": "\n".join(lines),
        "source": source,
        "updated_at": updated_at,
    }


@app.post("/api/refresh")
def refresh_digest(markets: Optional[list[MarketKey]] = Query(None)):
    _, source, updated_at = generate_market_digest(
        markets=markets, force_refresh=True
    )
    return {"status": "refreshed", "source": source, "updated_at": updated_at}


@app.get("/api/pulse", response_model=PulseResponse)
def get_pulse(
    tone: Tone = Query("brief"),
    refresh: bool = Query(False),
    markets: Optional[list[MarketKey]] = Query(None),
):
    data, source, updated_at = generate_market_digest(
        markets=markets, force_refresh=refresh
    )
    bullets = data["pulse"].get(tone) or FALLBACK_DIGEST["pulse"][tone]
    return PulseResponse(
        tone=tone,
        headline="Главное за сегодня",
        bullets=bullets,
        source=source,
        updated_at=updated_at,
    )


@app.get("/api/ideas", response_model=list[IdeaItem])
def get_ideas(
    refresh: bool = Query(False),
    markets: Optional[list[MarketKey]] = Query(None),
):
    data, _, _ = generate_market_digest(markets=markets, force_refresh=refresh)
    return data["ideas"]


@app.get("/api/antihype", response_model=list[RadarSignal])
def get_antihype(
    filter_type: RadarFilter = Query("all"),
    refresh: bool = Query(False),
    markets: Optional[list[MarketKey]] = Query(None),
):
    data, _, _ = generate_market_digest(markets=markets, force_refresh=refresh)
    items = data["radar"]
    if filter_type == "all":
        return items
    return [item for item in items if item.get("category") == filter_type]
