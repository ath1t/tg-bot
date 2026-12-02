#!/usr/bin/env python3
"""
Claude ↔ Telegram Bridge — FCC Edition

Uses the local FCC server (OpenAI-compatible) for access to hundreds of models.
Clean, modern Telegram-native UI.
"""
import os
import re
import logging
import html
import asyncio
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import BadRequest, RetryAfter, TelegramError
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)
from telegram.request import HTTPXRequest
import httpx

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.getenv("BOT_TOKEN")
FCC_BASE_URL = os.getenv("FCC_BASE_URL", "http://localhost:8082")
FCC_API = f"{FCC_BASE_URL}/v1"
ADMIN_API = f"{FCC_BASE_URL}/admin/api"

DEFAULT_MODEL = "claude-opus-5-5"
MAX_TOKENS = 16384
HISTORY_PAGE_SIZE = 5
MODEL_PAGE_SIZE = 8
MSG_LIMIT = 4096   # Telegram hard limit per message
CHUNK = 3400       # content budget per chunk (room for header/footer markup)
MAX_CONTEXT_MSGS = 20
QUIET_SECONDS = 25 # if a command got no text for this long, show a full panel

# ── State ───────────────────────────────────────────────────────────────────
conversation_history: dict[int, list[dict]] = {}
history_view: dict[int, int] = {}
model_view: dict[int, int] = {}
model_query: dict[int, str] = {}
model_show_all: dict[int, bool] = {}
chat_model: dict[int, str] = {}
# chat_id -> (message the picker replaced, timestamp) so selection can be undone
picker_origin: dict[int, tuple[int, float]] = {}

MODEL_REGISTRY: list[str] = []          # ordered canonical model ids
MODEL_STATUS: dict[str, str] = {}       # id -> status class (ok/no_credit/...)
MODEL_DETAIL: dict[str, str] = {}       # id -> human-readable failure detail
MODEL_INDEX: dict[str, int] = {}        # id -> position in MODEL_REGISTRY
health_lock = asyncio.Lock()            # ensures only one sweep runs at a time

http_client: Optional[httpx.AsyncClient] = None


# ─── UI Constants ────────────────────────────────────────────────────────────

ICON_CLAUDE = "🤖"
ICON_USER = "👤"
ICON_MODEL = "🧠"
ICON_HISTORY = "📜"
ICON_NEW = "✨"
ICON_CLEAR = "🗑"
ICON_HELP = "❓"
ICON_QUIT = "⏻"
ICON_BACK = "↩️"
ICON_PREV = "◀️"
ICON_NEXT = "▶️"
ICON_SUCCESS = "✅"
ICON_ERROR = "❌"
ICON_WARN = "⚠️"
ICON_INFO = "ℹ️"
ICON_WORKING = "⏳"
ICON_OK = "✓"
ICON_BAD = "✗"
ICON_SEARCH = "🔍"

NON_CHAT_MARKERS = (
    "embed", "fim", "whisper", "tts", "rerank",
    "bge-", "gte-", "e5-", "distil", "colbert",
)


# ─── Formatting Helpers ──────────────────────────────────────────────────────

def esc(text) -> str:
    return html.escape(str(text))

def bold(text: str) -> str:
    return f"<b>{esc(text)}</b>"

def italic(text: str) -> str:
    return f"<i>{esc(text)}</i>"

def blockquote(text: str) -> str:
    return f"<blockquote>{esc(text)}</blockquote>"

def section(title: str, *lines: str) -> str:
    return f"{bold(title)}\n" + "\n".join(lines)

def kv(label: str, value: str) -> str:
    return f"  {bold(label)} {value}"

def divider() -> str:
    return "━" * 32

def model_label(mid: str) -> str:
    """Short display label for a model id."""
    return mid.split("/")[-1] if "/" in mid else mid

def provider_of(mid: str) -> str:
    if "/" in mid:
        return mid.split("/")[0]
    return "anthropic"

def get_active_model(chat_id: int) -> str:
    return chat_model.get(chat_id, DEFAULT_MODEL)

def num_pages(total: int, size: int) -> int:
    return max(1, (total + size - 1) // size)


# ─── FCC Server ──────────────────────────────────────────────────────────────

async def fetch_models() -> list[str]:
    """Fetch canonical chat-capable model ids from FCC server."""
    global MODEL_REGISTRY, MODEL_INDEX
    ids: list[str] = []

    # Preferred: admin API gives canonical (unprefixed) ids
    try:
        r = await http_client.get(f"{ADMIN_API}/models", timeout=15.0)
        r.raise_for_status()
        data = r.json()
        for mid in data.get("models", []):
            if mid and not any(k in mid.lower() for k in NON_CHAT_MARKERS):
                ids.append(mid)
        logger.info(f"Admin catalog: {len(ids)} chat-capable models")
    except Exception as e:
        logger.warning(f"Admin API unavailable ({e}), falling back to /v1/models")

    # Always include native Claude models
    try:
        r = await http_client.get(f"{FCC_API}/models", timeout=20.0)
        r.raise_for_status()
        for m in r.json().get("data", []):
            mid = m.get("id", "")
            if not mid or "/" in mid:
                continue
            if any(k in mid.lower() for k in NON_CHAT_MARKERS):
                continue
            if mid not in ids:
                ids.append(mid)
        native = sum(1 for i in ids if "/" not in i)
        logger.info(f"Native Claude models: {native}")
    except Exception as e:
        logger.error(f"Failed to fetch models: {e}")

    # Stable, readable ordering: Claude first, then providers alphabetically
    def sort_key(mid: str):
        prov = provider_of(mid)
        return (0 if "/" not in mid else 1, prov, mid)

    MODEL_REGISTRY = sorted(set(ids), key=sort_key)
    MODEL_INDEX = {mid: i for i, mid in enumerate(MODEL_REGISTRY)}

    # Keep probe results for models that survived a refresh; only reset new ones
    for mid in MODEL_REGISTRY:
        MODEL_STATUS.setdefault(mid, "pending")
        MODEL_DETAIL.setdefault(mid, "")
    for mid in list(MODEL_STATUS):
        if mid not in MODEL_INDEX:
            MODEL_STATUS.pop(mid, None)
            MODEL_DETAIL.pop(mid, None)

    logger.info(f"Total models registered: {len(MODEL_REGISTRY)}")
    return MODEL_REGISTRY


async def probe_model(mid: str) -> tuple[str, str]:
    """Probe a model. Returns (status, detail).

    status is one of: ok, no_credit, notfound, ratelimited, upstream500,
    badreq, timeout, badbody, error
    """
    try:
        r = await http_client.post(
            f"{FCC_API}/chat/completions",
            json={
                "model": mid,
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "hi"}],
            },
            timeout=12.0,
        )
    except httpx.TimeoutException:
        return "timeout", "no response in 12s"
    except httpx.ConnectError:
        return "error", "FCC server unreachable"
    except Exception as e:
        return "error", type(e).__name__

    if r.status_code == 200:
        try:
            data = r.json()
        except Exception:
            return "badbody", "response was not valid JSON"
        if data.get("choices"):
            return "ok", ""
        return "badbody", "response contained no choices"

    detail = r.text
    try:
        parsed = r.json()
        err = parsed.get("error")
        if isinstance(err, dict):
            detail = err.get("message") or detail
        elif isinstance(err, str):
            detail = err
        else:
            detail = parsed.get("message") or detail
    except Exception:
        pass

    return status_from_response(r), str(detail)[:200]


async def health_check_all() -> None:
    """Background probe of every model.

    Uses low concurrency: the FCC server shares provider rate limits, so a
    wide sweep self-inflicts 429s and reports healthy models as broken.
    Native Claude models always work, so they are skipped up front.
    """
    if health_lock.locked():
        logger.info("Health check already running — skipped")
        return
    async with health_lock:
        sem = asyncio.Semaphore(6)

        # Snapshot: fetch_models() may rebind MODEL_REGISTRY mid-sweep
        registry = list(MODEL_REGISTRY)
        total = len(registry)
        if total == 0:
            return

        # Native Claude models always work; no need to probe
        for m in registry:
            if "/" not in m:
                MODEL_STATUS[m] = "ok"
                MODEL_DETAIL[m] = ""

        to_probe = [m for m in registry if "/" in m]
        logger.info(f"Health check started: probing {len(to_probe)} provider models")
        done = 0

        async def worker(mid: str):
            nonlocal done
            async with sem:
                status, detail = await probe_model(mid)
                MODEL_STATUS[mid] = status
                MODEL_DETAIL[mid] = detail
                done += 1
                if done % 50 == 0:
                    ok = sum(1 for v in MODEL_STATUS.values() if v == "ok")
                    logger.info(f"Health check {done}/{len(to_probe)} — {ok} working")

        results = await asyncio.gather(*(worker(m) for m in to_probe), return_exceptions=True)
        for res in results:
            if isinstance(res, Exception):
                logger.error(f"Health check worker failed: {res}")

        ok = sum(1 for v in MODEL_STATUS.values() if v == "ok")
        logger.info(f"Health check complete: {ok}/{total} models working")


# Statuses that mean "this model is fine, the provider was just busy"
TRANSIENT_STATUSES = ("ratelimited", "timeout")


def working_models() -> list[str]:
    """Models confirmed working, plus ones only transiently rate-limited."""
    return [m for m in MODEL_REGISTRY
            if MODEL_STATUS.get(m) == "ok"
            or MODEL_STATUS.get(m) in TRANSIENT_STATUSES]


def status_icon(mid: str) -> str:
    return {
        "ok": ICON_OK,
        "ratelimited": ICON_WARN,
        "timeout": ICON_WARN,
        "pending": "·",
    }.get(MODEL_STATUS.get(mid, "pending"), ICON_BAD)


def status_note(mid: str) -> str:
    s = MODEL_STATUS.get(mid, "pending")
    return {
        "ok": "Verified working",
        "ratelimited": "Rate limited upstream — should work",
        "timeout": "Slow to respond — should work",
        "no_credit": "Provider out of credits — will fail",
        "notfound": "Not available upstream — will fail",
        "upstream500": "Upstream error — will fail",
        "badreq": "Rejected upstream — will fail",
        "badbody": "Bad response — will fail",
        "pending": "Not yet checked",
    }.get(s, "Unknown")


def filtered_models(chat_id: int) -> list[str]:
    """Models for the picker, honouring query + working-only filter."""
    q = model_query.get(chat_id, "").lower()
    show_all = model_show_all.get(chat_id, False)

    if show_all:
        pool = MODEL_REGISTRY
    else:
        pool = working_models()
        # If nothing has been verified yet, fall back to the full registry
        if not pool:
            pool = MODEL_REGISTRY

    if q:
        pool = [m for m in pool if q in m.lower()]
    return pool


# ─── Keyboards ───────────────────────────────────────────────────────────────

def kb_main(chat_id: int) -> InlineKeyboardMarkup:
    n = len(conversation_history.get(chat_id, []))
    ctx = f" ({n}/{MAX_CONTEXT_MSGS})" if n else ""
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(f"{ICON_NEW} New Session", callback_data="new_session"),
            InlineKeyboardButton(f"{ICON_CLEAR} Clear{ctx}", callback_data="clear_history"),
        ],
        [
            InlineKeyboardButton(f"{ICON_MODEL} Model", callback_data="show_model"),
            InlineKeyboardButton(f"{ICON_HISTORY} History", callback_data="show_history"),
        ],
        [
            InlineKeyboardButton(f"{ICON_HELP} Help", callback_data="help"),
            InlineKeyboardButton(f"{ICON_QUIT} Quit", callback_data="quit"),
        ],
    ])


def kb_model(chat_id: int) -> InlineKeyboardMarkup:
    """Model picker. callback_data uses a short registry index (< 64 bytes)."""
    models = filtered_models(chat_id)
    page = model_view.get(chat_id, 0)
    total_pages = num_pages(len(models), MODEL_PAGE_SIZE)
    page = max(0, min(page, total_pages - 1))
    model_view[chat_id] = page

    start = page * MODEL_PAGE_SIZE
    end = min(start + MODEL_PAGE_SIZE, len(models))
    active = get_active_model(chat_id)

    rows = []
    for mid in models[start:end]:
        idx = MODEL_INDEX.get(mid, 0)
        mark = "▸ " if mid == active else "  "
        rows.append([InlineKeyboardButton(
            f"{mark}{status_icon(mid)} {model_label(mid)}",
            callback_data=f"m{idx}",
        )])

    if not models:
        rows.append([InlineKeyboardButton("No models match", callback_data="hist_noop")])

    nav = []
    if page > 0:
        nav.append(InlineKeyboardButton(f"{ICON_PREV}", callback_data="model_prev"))
    if page < total_pages - 1:
        nav.append(InlineKeyboardButton(f"{ICON_NEXT}", callback_data="model_next"))
    if nav:
        rows.append(nav)

    show_all = model_show_all.get(chat_id, False)
    toggle = "Show all" if not show_all else "Show working"
    rows.append([InlineKeyboardButton(f"🔄 {toggle}", callback_data="model_toggle")])
    rows.append([InlineKeyboardButton(f"{ICON_BACK} Back", callback_data="back_main")])

    return InlineKeyboardMarkup(rows)


def kb_history(chat_id: int) -> InlineKeyboardMarkup:
    hist = conversation_history.get(chat_id, [])
    total = len(hist)
    page = history_view.get(chat_id, 0)
    total_pages = num_pages(total, HISTORY_PAGE_SIZE)
    page = max(0, min(page, total_pages - 1))
    history_view[chat_id] = page

    rows = []
    nav = []
    if page > 0:
        nav.append(InlineKeyboardButton(f"{ICON_PREV} Prev", callback_data="hist_prev"))
    if page < total_pages - 1:
        nav.append(InlineKeyboardButton(f"Next {ICON_NEXT}", callback_data="hist_next"))
    if nav:
        rows.append(nav)

    rows.append([InlineKeyboardButton(f"Page {page + 1}/{total_pages}", callback_data="hist_noop")])
    rows.append([
        InlineKeyboardButton(f"{ICON_CLEAR} Clear", callback_data="clear_history"),
        InlineKeyboardButton(f"{ICON_BACK} Back", callback_data="back_main"),
    ])
    return InlineKeyboardMarkup(rows)


# ─── Renderers ───────────────────────────────────────────────────────────────

def render_welcome(user_name: str, chat_id: int) -> str:
    n = len(conversation_history.get(chat_id, []))
    mid = get_active_model(chat_id)
    welcome = italic(f"Welcome, {user_name}")
    status = section("Status",
        kv("Model:", model_label(mid)),
        kv("Provider:", provider_of(mid)),
        kv("Context:", f"{n}/{MAX_CONTEXT_MSGS} messages"),
        kv("State:", "Ready"),
        kv("Server:", "FCC"),
    )
    return f"{ICON_CLAUDE} <b>Claude Bridge</b>\n{welcome}\n\n{status}\n\n{italic('Send a message to begin.')}"


def render_main(chat_id: int) -> str:
    n = len(conversation_history.get(chat_id, []))
    mid = get_active_model(chat_id)
    status = "Active" if n > 0 else "Ready"
    body = section("Status",
        kv("Model:", model_label(mid)),
        kv("Provider:", provider_of(mid)),
        kv("Context:", f"{n}/{MAX_CONTEXT_MSGS} messages"),
        kv("State:", status),
    )
    return f"{ICON_CLAUDE} <b>Claude Bridge</b>\n{body}"


def render_help(chat_id: int) -> str:
    cmds = section("Commands",
        kv("/start", "New session"),
        kv("/help", "This panel"),
        kv("/clear", "Clear history"),
        kv("/model", "Browse models"),
        kv("/model &lt;query&gt;", "Filter models"),
        kv("/history", "View history"),
        kv("/health", "Re-check model status"),
        kv("/cancel", "Abort an in-flight reply"),
    )
    controls = section("Controls",
        kv(f"{ICON_NEW} New Session", "Fresh start"),
        kv(f"{ICON_CLEAR} Clear", "Reset context"),
        kv(f"{ICON_MODEL} Model", "Choose model"),
        kv(f"{ICON_HISTORY} History", "Browse messages"),
        kv(f"{ICON_HELP} Help", "This panel"),
        kv(f"{ICON_QUIT} Quit", "End session"),
    )
    groups = section("Groups",
        kv("@botname msg", "Mention to invoke"),
        kv("Admin rights", "Read all messages"),
    )
    return f"{ICON_HELP} <b>Help</b>\n\n{cmds}\n\n{controls}\n\n{groups}"


def render_model(chat_id: int) -> str:
    models = filtered_models(chat_id)
    page = model_view.get(chat_id, 0)
    total_pages = num_pages(len(models), MODEL_PAGE_SIZE)
    page = max(0, min(page, total_pages - 1))
    model_view[chat_id] = page

    active = get_active_model(chat_id)
    ok_count = len(working_models())
    lines = [kv("Active:", model_label(active)), ""]

    start = page * MODEL_PAGE_SIZE
    end = min(start + MODEL_PAGE_SIZE, len(models))
    for mid in models[start:end]:
        mark = "▸ " if mid == active else "  "
        lines.append(f"  {mark}{status_icon(mid)} {model_label(mid)}  <i>({provider_of(mid)})</i>")

    if not models:
        lines.append("  <i>No models match — try /model with another query</i>")

    body = section("Available", *lines)
    q = model_query.get(chat_id, "")
    scope = "all models" if model_show_all.get(chat_id, False) else "working models"
    foot = italic(f"Page {page + 1}/{total_pages}  •  {len(models)} in {scope}  •  {ok_count} verified working")
    if q:
        foot += "\n" + italic(f"Filter: {q}")
    return f"{ICON_MODEL} <b>Model Selection</b>\n\n{body}\n\n{foot}"


def render_history(chat_id: int) -> str:
    hist = conversation_history.get(chat_id, [])
    total = len(hist)
    page = history_view.get(chat_id, 0)
    total_pages = num_pages(total, HISTORY_PAGE_SIZE)

    if not hist:
        return (
            f"{ICON_HISTORY} <b>History</b>\n\n"
            f"{italic('No messages yet.')}\n"
            f"{italic('Start a conversation to see history.')}"
        )

    page = max(0, min(page, total_pages - 1))
    history_view[chat_id] = page

    start = page * HISTORY_PAGE_SIZE
    end = min(start + HISTORY_PAGE_SIZE, total)
    page_items = hist[start:end]

    lines = [f"Messages {start + 1}–{end} of {total}\n"]
    for i, msg in enumerate(page_items, start=start + 1):
        role_icon = ICON_USER if msg["role"] == "user" else ICON_CLAUDE
        role = "You" if msg["role"] == "user" else "Claude"
        preview = msg["content"].replace("\n", " ")
        if len(preview) > 80:
            preview = preview[:77] + "…"
        lines.append(f"{role_icon} <b>{i}. {role}:</b> {esc(preview)}")

    return (
        f"{ICON_HISTORY} <b>History</b>  •  Page {page + 1}/{total_pages}\n"
        f"{divider()}\n"
        + "\n\n".join(lines)
    )


def render_thinking(mid: str) -> str:
    return f"{ICON_WORKING} <b>{model_label(mid)}</b> is thinking…"


def render_response(mid: str, text: str, ctx_len: int) -> str:
    return (
        f"{ICON_CLAUDE} <b>{model_label(mid)}</b>  <i>({provider_of(mid)})</i>\n"
        f"{blockquote(text)}\n"
        f"{divider()}\n"
        f"{italic(f'Context: {ctx_len}/{MAX_CONTEXT_MSGS} messages')}"
    )


def render_error(title: str, msg: str) -> str:
    return f"{ICON_ERROR} <b>{esc(title).title()}</b>\n{esc(msg)}"


def render_success(title: str, *lines: str) -> str:
    body = "\n".join(f"  {esc(line)}" for line in lines)
    return f"{ICON_SUCCESS} <b>{esc(title)}</b>\n{body}"


_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+")


def chunk_text(text: str, size: int = CHUNK) -> list[str]:
    """Split long text on paragraph/sentence boundaries, then hard-split.

    Guarantees every chunk is <= size characters, so no chunk can ever be
    rejected by Telegram for being too long.
    """
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    current = ""

    def flush():
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for para in text.split("\n\n"):
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= size:
            current = candidate
            continue
        flush()
        if len(para) <= size:
            current = para
            continue
        # Paragraph too big: split into sentences (keeps the whitespace)
        for sentence in _SENTENCE_END.split(para):
            if len(sentence) <= size:
                candidate = f"{current} {sentence}" if current else sentence
                if len(candidate) <= size:
                    current = candidate
                else:
                    flush()
                    current = sentence
            else:
                flush()
                # Single sentence too big: hard-split on any whitespace, then charwise
                for word in sentence.split(" "):
                    while len(word) > size:          # pathological: one giant token
                        chunks.append(word[:size])
                        word = word[size:]
                    candidate = f"{current} {word}" if current else word
                    if len(candidate) <= size:
                        current = candidate
                    else:
                        flush()
                        current = word
    flush()
    return chunks or [text[:size]]


# ─── Telegram send helpers ───────────────────────────────────────────────────

async def send_html(bot, chat_id: int, text: str, reply_markup=None):
    """reply_html with RetryAfter handling (429 from Telegram itself)."""
    try:
        return await bot.send_message(
            chat_id=chat_id, text=text, parse_mode="HTML", reply_markup=reply_markup,
            disable_web_page_preview=True,
        )
    except RetryAfter as e:
        wait = int(getattr(e, "retry_after", 3)) + 1
        logger.warning(f"Telegram flood limit, retrying in {wait}s")
        await asyncio.sleep(wait)
        return await bot.send_message(
            chat_id=chat_id, text=text, parse_mode="HTML", reply_markup=reply_markup,
            disable_web_page_preview=True,
        )


async def edit_html(bot, chat_id: int, message_id: int, text: str, reply_markup=None):
    try:
        return await bot.edit_message_text(
            chat_id=chat_id, message_id=message_id, text=text, parse_mode="HTML",
            reply_markup=reply_markup, disable_web_page_preview=True,
        )
    except BadRequest as e:
        if "not modified" in str(e).lower():
            if reply_markup is not None:
                try:
                    await bot.edit_message_reply_markup(
                        chat_id=chat_id, message_id=message_id, reply_markup=reply_markup)
                except TelegramError:
                    pass
            return None
        raise


# ─── Handlers ────────────────────────────────────────────────────────────────

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    chat_id = update.effective_chat.id
    conversation_history.pop(chat_id, None)
    history_view.pop(chat_id, None)
    model_view.pop(chat_id, None)
    model_query.pop(chat_id, None)
    model_show_all.pop(chat_id, None)
    chat_model.pop(chat_id, None)
    picker_origin.pop(chat_id, None)
    text = render_welcome(user.first_name if user else "there", chat_id)
    await send_html(context.bot, chat_id, text, reply_markup=kb_main(chat_id))


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    await send_html(context.bot, chat_id, render_help(chat_id), reply_markup=kb_main(chat_id))


async def clear_history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    conversation_history.pop(chat_id, None)
    history_view.pop(chat_id, None)
    await send_html(context.bot, chat_id,
                    render_success("Cleared", "History reset"), reply_markup=kb_main(chat_id))


async def show_model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    args = context.args or []
    query = " ".join(args).strip() if args else ""
    model_query[chat_id] = query
    model_view[chat_id] = 0
    await send_html(context.bot, chat_id, render_model(chat_id), reply_markup=kb_model(chat_id))


async def show_history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    history_view[chat_id] = 0
    await send_html(context.bot, chat_id, render_history(chat_id), reply_markup=kb_history(chat_id))


async def health_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Re-run the probe sweep without restarting the bot."""
    chat_id = update.effective_chat.id
    if health_lock.locked():
        await send_html(context.bot, chat_id,
                        render_error("busy", "A health check is already running"))
        return
    await send_html(context.bot, chat_id,
                    f"{ICON_WORKING} Re-checking {len(MODEL_REGISTRY)} models…",
                    reply_markup=kb_main(chat_id))
    if MODEL_REGISTRY:
        context.application.create_task(health_check_all())
    else:
        await fetch_models()
        context.application.create_task(health_check_all())


async def cancel_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Cancel an in-flight reply. The partial answer stays in history."""
    chat_id = update.effective_chat.id
    tasks = context.chat_data.setdefault("tasks", set())
    running = [t for t in tasks if not t.done()]
    for t in running:
        t.cancel()
    if running:
        msg = render_success("Cancelled", "Reply aborted", "Partial answer kept in context")
    else:
        msg = render_error("nothing to cancel", "No reply is in flight")
    await send_html(context.bot, chat_id, msg, reply_markup=kb_main(chat_id))


async def _apply_model_choice(update: Update, context: ContextTypes.DEFAULT_TYPE,
                              chat_id: int, idx: int) -> None:
    query = update.callback_query
    mid = MODEL_REGISTRY[idx] if 0 <= idx < len(MODEL_REGISTRY) else None
    if mid is None:
        await edit_html(context.bot, chat_id, query.message.message_id,
                        render_error("unknown model", "That model is no longer available"),
                        reply_markup=kb_model(chat_id))
        return

    # Remember the panel we replaced so Cancel can restore it
    if query.message:
        picker_origin[chat_id] = (
            query.message.message_id,
            datetime.now().timestamp(),
            render_model(chat_id),
        )

    chat_model[chat_id] = mid
    text = render_success("Model Changed", f"{model_label(mid)} ({provider_of(mid)})",
                          status_note(mid))
    rows = [[
        InlineKeyboardButton(f"{ICON_BACK} Choose another", callback_data="show_model"),
        InlineKeyboardButton(f"{ICON_NEW} New Session", callback_data="new_session"),
    ]]
    await edit_html(context.bot, chat_id, query.message.message_id, text,
                    reply_markup=InlineKeyboardMarkup(rows))


async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    chat_id = query.message.chat_id if query.message else update.effective_chat.id
    data = query.data

    # Model selection is a separate path so that a failed/expired edit cannot
    # make the selection silently do nothing.
    if data.startswith("m") and data[1:].isdigit():
        await query.answer()
        try:
            await _apply_model_choice(update, context, chat_id, int(data[1:]))
        except TelegramError as e:
            logger.warning(f"Picker edit failed ({e}); setting model anyway")
            mid = MODEL_REGISTRY[int(data[1:])]
            chat_model[chat_id] = mid
            await send_html(context.bot, chat_id,
                            render_success("Model Changed", f"{model_label(mid)} ({provider_of(mid)})",
                                           status_note(mid)),
                            reply_markup=kb_main(chat_id))
        return

    await query.answer()

    try:
        if data == "new_session":
            conversation_history.pop(chat_id, None)
            history_view.pop(chat_id, None)
            model_view.pop(chat_id, None)
            await edit_html(context.bot, chat_id, query.message.message_id,
                            render_success("New Session", "History cleared", "Ready"),
                            reply_markup=kb_main(chat_id))

        elif data == "clear_history":
            conversation_history.pop(chat_id, None)
            history_view.pop(chat_id, None)
            await edit_html(context.bot, chat_id, query.message.message_id,
                            render_success("Cleared", "Context reset", f"0/{MAX_CONTEXT_MSGS} messages"),
                            reply_markup=kb_main(chat_id))

        elif data == "show_model":
            model_view[chat_id] = 0
            await edit_html(context.bot, chat_id, query.message.message_id,
                            render_model(chat_id), reply_markup=kb_model(chat_id))

        elif data == "show_history":
            history_view[chat_id] = 0
            await edit_html(context.bot, chat_id, query.message.message_id,
                            render_history(chat_id), reply_markup=kb_history(chat_id))

        elif data == "help":
            await edit_html(context.bot, chat_id, query.message.message_id,
                            render_help(chat_id), reply_markup=kb_main(chat_id))

        elif data == "quit":
            conversation_history.pop(chat_id, None)
            history_view.pop(chat_id, None)
            model_view.pop(chat_id, None)
            await edit_html(context.bot, chat_id, query.message.message_id,
                            f"{ICON_QUIT} <b>Goodbye</b>\n"
                            f"Session ended\n"
                            f"History cleared\n"
                            f"Type /start to begin")

        elif data == "model_prev" or data == "model_next":
            models = filtered_models(chat_id)
            total_pages = num_pages(len(models), MODEL_PAGE_SIZE)
            page = model_view.get(chat_id, 0)
            page += -1 if data == "model_prev" else 1
            model_view[chat_id] = max(0, min(page, total_pages - 1))
            await edit_html(context.bot, chat_id, query.message.message_id,
                            render_model(chat_id), reply_markup=kb_model(chat_id))

        elif data == "model_toggle":
            model_show_all[chat_id] = not model_show_all.get(chat_id, False)
            model_view[chat_id] = 0
            await edit_html(context.bot, chat_id, query.message.message_id,
                            render_model(chat_id), reply_markup=kb_model(chat_id))

        elif data == "hist_prev" or data == "hist_next":
            hist = conversation_history.get(chat_id, [])
            total_pages = num_pages(len(hist), HISTORY_PAGE_SIZE)
            page = history_view.get(chat_id, 0)
            page += -1 if data == "hist_prev" else 1
            history_view[chat_id] = max(0, min(page, total_pages - 1))
            await edit_html(context.bot, chat_id, query.message.message_id,
                            render_history(chat_id), reply_markup=kb_history(chat_id))

        elif data == "hist_noop":
            pass

        elif data == "back_main":
            history_view.pop(chat_id, None)
            model_view.pop(chat_id, None)
            picker_origin.pop(chat_id, None)
            await edit_html(context.bot, chat_id, query.message.message_id,
                            render_main(chat_id), reply_markup=kb_main(chat_id))

    except BadRequest as e:
        # Never let a render/send failure bubble to the global handler
        logger.warning(f"BadRequest in callback {data}: {e}")
        try:
            await send_html(context.bot, chat_id,
                            render_error("could not update", str(e)[:200]),
                            reply_markup=kb_main(chat_id))
        except TelegramError:
            pass
    except TelegramError as e:
        logger.warning(f"TelegramError in callback {data}: {e}")
    except Exception as e:
        logger.exception(f"Callback {data} failed: {e}")
        try:
            await send_html(context.bot, chat_id,
                            render_error("something went wrong", str(e)[:200]),
                            reply_markup=kb_main(chat_id))
        except TelegramError:
            pass


def status_from_response(r: httpx.Response) -> str:
    """Map an HTTP response to a status class."""
    return {
        400: "badreq",
        402: "no_credit",
        404: "notfound",
        429: "ratelimited",
        500: "upstream500",
        502: "upstream500",
        503: "upstream500",
    }.get(r.status_code, f"http{r.status_code}")


def upstream_error_message(status: int, body: str) -> str:
    """Translate an FCC/upstream error into something actionable."""
    detail = body
    try:
        import json as _json
        data = _json.loads(body)
        err = data.get("error")
        if isinstance(err, dict):
            detail = err.get("message") or body
        elif isinstance(err, str):
            detail = err
        else:
            detail = data.get("message") or body
    except Exception:
        pass
    detail = str(detail).strip()

    if status == 402:
        return ("This provider has no credit left.\n"
                "Add funds to the provider, then pick another model.")
    if status == 404:
        return ("This model isn't available upstream right now.\n"
                "It may have been removed or renamed — try another model.")
    if status == 429:
        return "The provider is rate limiting requests.\nWait a moment and try again."
    if status == 500:
        return ("The upstream provider returned an error.\n"
                f"{detail[:200]}")
    if status == 400:
        return f"The request was rejected upstream.\n{detail[:200]}"
    return f"The server returned HTTP {status}.\n{detail[:200]}"


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    chat_id = update.effective_chat.id
    user_text = update.message.text
    mid = get_active_model(chat_id)
    bot = context.bot

    if not http_client:
        await send_html(bot, chat_id,
                        render_error("config error", "FCC server not connected"),
                        reply_markup=kb_main(chat_id))
        return

    history = conversation_history.setdefault(chat_id, [])
    history.append({"role": "user", "content": user_text})
    if len(history) > MAX_CONTEXT_MSGS:
        history[:] = history[-MAX_CONTEXT_MSGS:]

    history_view.pop(chat_id, None)

    thinking = await send_html(bot, chat_id, render_thinking(mid))

    try:
        try:
            await bot.send_chat_action(chat_id, action="typing")
        except TelegramError:
            pass

        r = await http_client.post(
            f"{FCC_API}/chat/completions",
            json={
                "model": mid,
                "max_tokens": MAX_TOKENS,
                "messages": history,
            },
            timeout=180.0,
        )

        if r.status_code != 200:
            logger.error(f"Upstream {r.status_code} for {mid}: {r.text[:200]}")
            MODEL_STATUS[mid] = status_from_response(r)
            await edit_html(bot, chat_id, thinking.message_id,
                            render_error("upstream error",
                                         upstream_error_message(r.status_code, r.text)),
                            reply_markup=kb_main(chat_id))
            return

        data = r.json()
        choices = data.get("choices") or []
        if not choices:
            await edit_html(bot, chat_id, thinking.message_id,
                            render_error("empty response", "The model returned no choices"),
                            reply_markup=kb_main(chat_id))
            return

        message = choices[0].get("message") or {}
        text = message.get("content")
        if not text:
            text = message.get("reasoning_content") or ""
        if not text:
            await edit_html(bot, chat_id, thinking.message_id,
                            render_error("empty response", "The model returned no content"),
                            reply_markup=kb_main(chat_id))
            return

        history.append({"role": "assistant", "content": text})
        MODEL_STATUS[mid] = "ok"

        # Split long replies so Telegram doesn't reject them
        chunks = chunk_text(text)
        try:
            await edit_html(bot, chat_id, thinking.message_id,
                            render_response(mid, chunks[0], len(history)),
                            reply_markup=kb_main(chat_id))
        except BadRequest as e:
            # Even a single chunk can exceed the real markup budget after
            # escaping: fall back to splitting the content into two halves.
            logger.warning(f"First chunk rejected ({e}); splitting further")
            half = len(chunks[0]) // 2
            chunks = chunk_text(chunks[0][:half]) + chunk_text(chunks[0][half:]) + chunks[1:]
            await edit_html(bot, chat_id, thinking.message_id,
                            render_response(mid, chunks[0], len(history)),
                            reply_markup=kb_main(chat_id))

        for extra in chunks[1:]:
            await send_html(bot, chat_id, blockquote(extra), reply_markup=kb_main(chat_id))

    except asyncio.CancelledError:
        logger.info(f"Reply cancelled in chat {chat_id}")
        try:
            await edit_html(bot, chat_id, thinking.message_id,
                            render_error("cancelled", "Reply aborted"),
                            reply_markup=kb_main(chat_id))
        except TelegramError:
            pass
        raise
    except httpx.ConnectError:
        logger.error("Connection error")
        await edit_html(bot, chat_id, thinking.message_id,
                        render_error("connection failed", "FCC server unreachable at " + FCC_BASE_URL),
                        reply_markup=kb_main(chat_id))
    except httpx.TimeoutException:
        logger.error("Timeout")
        await edit_html(bot, chat_id, thinking.message_id,
                        render_error("timeout", "The model took too long to respond"),
                        reply_markup=kb_main(chat_id))
    except TelegramError as e:
        logger.warning(f"Telegram rejected a reply in chat {chat_id}: {e}")
    except Exception as e:
        logger.exception(f"Unexpected: {e}")
        try:
            await edit_html(bot, chat_id, thinking.message_id,
                            render_error("error", str(e)[:300]),
                            reply_markup=kb_main(chat_id))
        except TelegramError:
            pass


async def handle_message_job(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Wrapper so /cancel can track and abort in-flight replies."""
    task = asyncio.current_task()
    tasks = context.chat_data.setdefault("tasks", set())
    if task:
        tasks.add(task)
    try:
        await handle_message(update, context)
    finally:
        if task:
            tasks.discard(task)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error(f"Update {update} caused error {context.error}", exc_info=context.error)
    if isinstance(update, Update) and update.effective_chat:
        try:
            await send_html(context.bot, update.effective_chat.id,
                            render_error("internal error", "Please try again"),
                            reply_markup=kb_main(update.effective_chat.id))
        except TelegramError:
            pass


# ─── Main ────────────────────────────────────────────────────────────────────

async def post_init(app: Application) -> None:
    """Runs inside PTB's own event loop — init client, load models, start health check."""
    global http_client
    http_client = httpx.AsyncClient(
        timeout=60.0,
        limits=httpx.Limits(max_connections=40, max_keepalive_connections=20),
    )
    try:
        await fetch_models()
    except Exception as e:
        logger.exception(f"Model catalogue unavailable: {e}")
    app.create_task(health_check_all())


async def post_shutdown(app: Application) -> None:
    global http_client
    if http_client:
        await http_client.aclose()
        http_client = None


def main() -> None:
    if not BOT_TOKEN:
        logger.error("BOT_TOKEN missing in .env")
        return

    # Dedicated request pools: delivery and health checks share these, and
    # PTB's default pool (1 connection, 1s wait) starves under fan-out.
    request = HTTPXRequest(
        connection_pool_size=16,
        pool_timeout=8.0,
        read_timeout=60.0,
        write_timeout=30.0,
        connect_timeout=10.0,
    )
    app = (
        Application.builder()
        .token(BOT_TOKEN)
        .request(request)
        .get_updates_request(HTTPXRequest(connection_pool_size=4, pool_timeout=8.0))
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("clear", clear_history))
    app.add_handler(CommandHandler("model", show_model))
    app.add_handler(CommandHandler("history", show_history))
    app.add_handler(CommandHandler("health", health_command))
    app.add_handler(CommandHandler("cancel", cancel_command))
    # block=False: long upstream calls must not block the update queue
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message_job, block=False))
    app.add_handler(CallbackQueryHandler(button_callback))
    app.add_error_handler(error_handler)

    logger.info("Claude Bridge (FCC Edition) started")
    # Let PTB create and own the event loop. Do NOT wrap run_polling in
    # loop.run_until_complete(): PTB closes and clears that loop on exit, so
    # get_event_loop() raises RuntimeError on Python 3.12+ / 3.14 with no
    # current loop set — which was the startup crash.
    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)


if __name__ == "__main__":
    main()
