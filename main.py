import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, Query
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

app = FastAPI(title="AntiHype API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Tone = Literal["cynic", "trader", "brief"]
RadarFilter = Literal["all", "quiet_panic", "overheated_consensus"]


class PulseResponse(BaseModel):
    tone: Tone
    headline: str = "Главное за сегодня"
    bullets: list[str]
    source: str = "fallback"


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

CACHE: dict = {"ts": 0.0, "data": None, "source": "fallback"}
CACHE_TTL = 900  # 15 минут кэша

RSS_FEEDS = [
    "https://rssexport.rbc.ru/rbcnews/news/30/full.rss",
    "https://www.cbr.ru/rss/eventrss",
]


def fetch_fresh_headlines(limit: int = 12) -> list[str]:
    headlines: list[str] = []
    with httpx.Client(timeout=6.0, follow_redirects=True) as client:
        for url in RSS_FEEDS:
            try:
                resp = client.get(url)
                if resp.status_code != 200:
                    continue
                root = ET.fromstring(resp.text)
                for item in root.findall(".//item/title"):
                    if item.text:
                        headlines.append(item.text.strip())
                    if len(headlines) >= limit:
                        return headlines
            except Exception:
                continue
    return headlines


def generate_market_digest() -> tuple[dict, str]:
    now = time.time()
    if CACHE["data"] and (now - CACHE["ts"] < CACHE_TTL):
        return CACHE["data"], CACHE["source"]

    if not LLM_API_KEY:
        return FALLBACK_DIGEST, "fallback (no API key)"

    headlines = fetch_fresh_headlines()
    news_block = (
        "\n".join(f"- {h}" for h in headlines)
        if headlines
        else "Свежих RSS-заголовков нет, опирайся на общую макроэкономическую повестку РФ."
    )

    prompt = f"""Ты — редактор финансового анти-хайп дайджеста для частных инвесторов.
На основе свежих новостей ниже сформируй краткую аналитику строго в формате JSON без markdown-обертки.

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
            CACHE["ts"] = now
            CACHE["data"] = parsed
            CACHE["source"] = f"llm:{LLM_MODEL}"
            return parsed, CACHE["source"]
    except Exception as e:
        print(f"[LLM fallback] {e}")

    return FALLBACK_DIGEST, "fallback (llm error)"


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_configured": bool(LLM_API_KEY),
        "model": LLM_MODEL,
    }


@app.get("/api/pulse", response_model=PulseResponse)
def get_pulse(tone: Tone = Query("brief")):
    data, source = generate_market_digest()
    bullets = data["pulse"].get(tone) or FALLBACK_DIGEST["pulse"][tone]
    return PulseResponse(
        tone=tone,
        headline="Главное за сегодня",
        bullets=bullets,
        source=source,
    )


@app.get("/api/ideas", response_model=list[IdeaItem])
def get_ideas():
    data, _ = generate_market_digest()
    return data["ideas"]


@app.get("/api/antihype", response_model=list[RadarSignal])
def get_antihype(filter_type: RadarFilter = Query("all")):
    data, _ = generate_market_digest()
    items = data["radar"]
    if filter_type == "all":
        return items
    return [item for item in items if item.get("category") == filter_type]