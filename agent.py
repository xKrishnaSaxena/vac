"""
agent.py — Pure calling agent. No UI, no DB (except async logging to Mongo), no web server.

    python agent.py dev          (dev mode — auto-reload)
"""

import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterable

import aiohttp
from dotenv import load_dotenv
from livekit import api
from livekit.agents import (
    JobContext,
    JobProcess,
    ModelSettings,
    WorkerOptions,
    cli,
    TurnHandlingOptions,
    function_tool,
    get_job_context,
)
from livekit.agents.metrics import ModelUsageCollector
from livekit.agents.voice import Agent, AgentSession
from livekit.plugins import google, sarvam, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from google import genai
import motor.motor_asyncio

from language_config import get_language_config

load_dotenv()

logger = logging.getLogger("calling-agent")
logger.setLevel(logging.INFO)

genai_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
mongo_client = motor.motor_asyncio.AsyncIOMotorClient(MONGO_URI)
db = mongo_client["casagrand_db"]
site_visit_collection = db["interested_site_visits"]

# ── Tuning from env ────────────────────────────────────────────────────────────
STT_SAMPLE_RATE = int(os.getenv("SARVAM_STT_SAMPLE_RATE", "8000"))
TTS_SAMPLE_RATE = int(os.getenv("SARVAM_TTS_SAMPLE_RATE", str(STT_SAMPLE_RATE)))
TTS_MIN_BUFFER_SIZE = int(os.getenv("SARVAM_TTS_MIN_BUFFER_SIZE", "35"))
TTS_MAX_CHUNK_LENGTH = int(os.getenv("SARVAM_TTS_MAX_CHUNK_LENGTH", "120"))
MIN_ENDPOINTING_DELAY = float(os.getenv("MIN_ENDPOINTING_DELAY", "0.20"))
MAX_ENDPOINTING_DELAY = float(os.getenv("MAX_ENDPOINTING_DELAY", "1.20"))
# Minimum number of user turns before a call is considered "qualifyable".
# Below this we mark the lead as incomplete (retryable) instead of running
# Gemini scoring on a couple of half-sentences. Tune via env if 4 turns
# out to be too aggressive or too lenient in production.
INCOMPLETE_TURN_THRESHOLD = int(os.getenv("INCOMPLETE_TURN_THRESHOLD", "4"))

# ── Silence handling ───────────────────────────────────────────────────────────
# Watchdog: if the lead stops responding, the agent gives up to MAX_SILENCE_PROMPTS
# gentle nudges ("hello, are you still there?") before hanging up the call.
#
# Timeline (defaults):
#   user goes quiet → wait 8s → nudge 1
#   still quiet     → wait 6s → nudge 2
#   still quiet     → wait 6s → nudge 3
#   still quiet     → wait 6s → hang up (silence_timeout)
#
# Total: ~26s of silence before the call is dropped. Resets to zero on EVERY
# user turn, so a slow-but-engaged lead never trips the watchdog.
SILENCE_FIRST_DELAY = float(os.getenv("SILENCE_FIRST_DELAY", "8.0"))
SILENCE_FOLLOWUP_DELAY = float(os.getenv("SILENCE_FOLLOWUP_DELAY", "6.0"))
MAX_SILENCE_PROMPTS = int(os.getenv("MAX_SILENCE_PROMPTS", "3"))

# Hard upper bound on call duration. After this many seconds the call is
# force-hung-up regardless of state. Defends against runaway sessions where
# the LLM and the lead get stuck in a loop and burn SIP minutes.
HARD_CALL_TIMEOUT = float(os.getenv("HARD_CALL_TIMEOUT", "300.0"))

# ── Config file ────────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent / "agent_config.json"


def _load_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def _flush_logs() -> None:
    """Force-flush log handlers. Critical during shutdown — without this,
    the last 8+ seconds of logs can get eaten by the process being killed
    before stdout flushes on Windows."""
    for h in logger.handlers:
        try:
            h.flush()
        except Exception:
            pass
    for h in logging.getLogger().handlers:
        try:
            h.flush()
        except Exception:
            pass


async def evaluate_site_visit_intent(transcript_text: str) -> str:
    """Legacy binary intent check, kept for backward compat with Mongo logging."""
    prompt = f"""
    Analyze the following real estate sales call transcript.
    Decide if the user is 'interested' in a site visit or property visit.
    Respond with ONLY ONE WORD: "interested" or "uninterested".

    Transcript:
    {transcript_text}
    """

    response = await genai_client.aio.models.generate_content(
        model='gemini-2.5-flash-lite',
        contents=prompt
    )
    return response.text.strip().lower()


# ── 5-level interest scoring (PRD §5.5) ───────────────────────────────────────
# 5=Hot  4=Warm  3=Interested  2=Maybe  1=Not Interested
#
# IMPORTANT — why this uses aiohttp instead of the google-genai SDK:
#
# This function is called from `_on_shutdown`, which runs *during* LiveKit's
# job teardown. The google-genai SDK (`genai_client.aio.models.generate_content`)
# relies on a shared ThreadPoolExecutor that livekit.agents tears down as
# part of that lifecycle. By the time we call it, the executor is already
# gone and every request fails with "Executor shutdown has been called" —
# the except clause swallows the error and the function returns the default
# `1`, so every lead gets stamped not_interested regardless of how the call
# actually went. (Confirmed in logs across the 2026-04-07 test campaign.)
#
# We bypass the SDK and POST directly to the Gemini REST API via aiohttp,
# which uses our own ClientSession and lifecycle. This is the same pattern
# `post_qualification` already uses successfully from the same shutdown
# callback. The function signature and return contract are unchanged so no
# caller needs to know.
GEMINI_REST_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_SCORING_MODEL = os.getenv("GEMINI_SCORING_MODEL", "gemini-2.5-flash-lite")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


async def evaluate_interest_score(transcript_text: str) -> int:
    """Ask Gemini for a 1..5 interest score. Returns 1 on any parse failure."""
    if not GOOGLE_API_KEY:
        logger.warning("GOOGLE_API_KEY/GEMINI_API_KEY not set — defaulting score to 1")
        return 1

    prompt = f"""You are scoring a real estate sales call transcript on a 1..5 interest scale.

5 = Hot: ready to buy, explicitly wants a site visit now.
4 = Warm: clearly interested, asking detailed questions about price/units/location.
3 = Interested: shows curiosity, engaged but needs more info.
2 = Maybe: non-committal, might follow up later, vague.
1 = Not interested: explicitly declined, hung up, or told us not to call.

Respond with ONLY a single digit from 1 to 5. No words, no punctuation.

Transcript:
{transcript_text}
"""

    url = f"{GEMINI_REST_BASE}/{GEMINI_SCORING_MODEL}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 5,
        },
    }

    try:
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                url,
                params={"key": GOOGLE_API_KEY},
                json=payload,
            ) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    logger.error(
                        "Gemini scoring REST call failed %s: %s", resp.status, body
                    )
                    return 1
                data = await resp.json()

        # Response shape:
        #   { "candidates": [ { "content": { "parts": [ { "text": "5" } ] } } ] }
        try:
            raw = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as e:
            logger.error("Gemini response shape unexpected: %s — %s", e, data)
            return 1

        text = (raw or "").strip()
        match = re.search(r"[1-5]", text)
        if not match:
            logger.warning(
                "Gemini returned no 1-5 digit (raw=%r) — defaulting to 1", text
            )
            return 1
        score = int(match.group(0))
        logger.info("Gemini scored transcript (raw=%r) → %d", text, score)
        return score
    except Exception as e:
        logger.error("evaluate_interest_score failed: %s", e)
        return 1


# ── Structured profile extraction (Gemini, end-of-call) ───────────────────────
#
# Why this exists alongside the per-turn keyword extractor:
#
# extract_lead_preferences() runs on every transcript chunk and uses brittle
# Tamil/English keyword matching to populate `lead_profile` in real time so
# the agent's `update_memory` can include "current preferences" in the system
# prompt mid-call. That's good for in-call context but terrible for the
# persisted record because:
#   - it has no budget extraction at all
#   - one Tamil transliteration variant ("இன்வெஸ்ட்மென்ட்" vs "இன்வெஸ்ட்மெண்ட்")
#     misses the keyword entirely
#   - it can't handle phrases like "ninety lakhs" / "1.2 crore" / "cr"
#
# So at the end of the call we ask Gemini to read the FULL transcript once
# and return a structured JSON profile. This gets merged into the keyword
# profile (Gemini wins on conflicts) and POSTed to /api/voice/qualify so
# the backend stores the actually-extracted preferences, not the brittle
# subset the runtime keyword matcher caught.
async def extract_profile_with_gemini(transcript_text: str) -> dict:
    """Ask Gemini to extract structured profile fields from a call transcript.

    Returns a dict with the same shape as lead_profile (minus name + language).
    Returns {} on any failure — caller should fall back to the keyword profile.
    """
    if not GOOGLE_API_KEY:
        logger.warning("GOOGLE_API_KEY not set — skipping Gemini profile extract")
        return {}
    if not transcript_text or not transcript_text.strip():
        return {}

    prompt = f"""Extract structured information from this real estate sales call transcript.
The call is in Tamil + English mix. Both scripts are valid input.

Return ONLY a JSON object (no markdown fences, no commentary) with EXACTLY these keys:
{{
  "preferred_bhk": "2 B H K" | "3 B H K" | "4 B H K" | null,
  "budget": "<short string like '90 lakhs' or '1.2 crore'>" | null,
  "timeline": "immediate" | "1-3 months" | "3-6 months" | "6-12 months" | "next year" | null,
  "purpose": "investment" | "self-use" | "family" | "rental" | null,
  "family_size": "<number as string>" | null,
  "location_preference": "<area name>" | null,
  "interest_level": "hot" | "warm" | "interested" | "maybe" | "not interested" | null,
  "site_visit_willingness": "positive" | "negative" | null,
  "callback_time": "<short phrase like 'evening' or 'tomorrow'>" | null,
  "busy": true | false,
  "not_interested": true | false
}}

Rules:
- Use null for any field the lead did NOT explicitly mention. Do not infer.
- "budget" should be the spoken amount, normalized to English: "90 lakhs", "1.5 crore", "75 L".
- For amounts, accept Tamil words: "ஒரு கோடி" → "1 crore", "தொண்ணூறு லட்சம்" → "90 lakhs", "90 லாக்ஸ்" → "90 lakhs".
- For "investment" recognize spelling variants: "investment", "invest", "முதலீடு", "இன்வெஸ்ட்மெண்ட்", "இன்வெஸ்ட்மென்ட்", "இன்வெஸ்ட்".
- For BHK normalize to "2 B H K" / "3 B H K" / "4 B H K" with spaces.
- "site_visit_willingness" = "positive" only if the lead clearly agreed to visit (saying "ok", "yes", "சரி" to a visit question counts).
- Booleans: omit them only if truly unknown — default both to false.

Transcript:
{transcript_text}
"""

    url = f"{GEMINI_REST_BASE}/{GEMINI_SCORING_MODEL}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 500,
            "responseMimeType": "application/json",
        },
    }

    try:
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                url,
                params={"key": GOOGLE_API_KEY},
                json=payload,
            ) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    logger.error(
                        "Gemini profile extract failed %s: %s", resp.status, body
                    )
                    return {}
                data = await resp.json()

        try:
            raw = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as e:
            logger.error("Gemini profile extract response shape unexpected: %s", e)
            return {}

        text = (raw or "").strip()
        # Strip ``` fences if Gemini ignored the no-markdown instruction
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE)

        try:
            extracted = json.loads(text)
        except json.JSONDecodeError as e:
            logger.error(
                "Gemini profile extract JSON parse failed: %s — raw=%r",
                e, text[:200],
            )
            return {}

        if not isinstance(extracted, dict):
            return {}
        logger.info("Gemini extracted profile: %s", json.dumps(extracted, ensure_ascii=False))
        return extracted
    except Exception as e:
        logger.error("extract_profile_with_gemini failed: %s", e)
        return {}


# ── Backend integration ───────────────────────────────────────────────────────
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:4000").rstrip("/")
VOICE_AGENT_API_KEY = os.getenv("VOICE_AGENT_API_KEY")

# Directory for local transcript backups when backend POSTs fail.
# Default changed from "/tmp/transcript_backups" (which silently fails on
# Windows because it resolves to C:\tmp which often can't be created) to
# a folder right next to agent.py. Override via TRANSCRIPT_BACKUP_DIR env
# var in production if you want a different path.
TRANSCRIPT_BACKUP_DIR = Path(
    os.getenv(
        "TRANSCRIPT_BACKUP_DIR",
        str(Path(__file__).parent / "transcript_backups"),
    )
)

MAX_POST_RETRIES = 3
POST_RETRY_BASE_DELAY = 1.0  # seconds, doubles each retry


async def _post_with_retry(
    url: str,
    payload: dict,
    headers: dict,
    label: str,
    max_retries: int = MAX_POST_RETRIES,
) -> bool:
    """POST with exponential-backoff retry. Returns True on success."""
    timeout = aiohttp.ClientTimeout(total=15)
    for attempt in range(1, max_retries + 1):
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, json=payload, headers=headers) as resp:
                    body = await resp.text()
                    if resp.status >= 500:
                        # Server error — worth retrying
                        logger.warning(
                            "%s attempt %d/%d got %s: %s",
                            label, attempt, max_retries, resp.status, body,
                        )
                    elif resp.status >= 400:
                        # Client error — retrying won't help
                        logger.error("%s failed %s: %s", label, resp.status, body)
                        return False
                    else:
                        logger.info("%s ok: %s", label, body)
                        return True
        except Exception as e:
            logger.warning("%s attempt %d/%d exception: %s", label, attempt, max_retries, e)

        if attempt < max_retries:
            delay = POST_RETRY_BASE_DELAY * (2 ** (attempt - 1))
            await asyncio.sleep(delay)

    logger.error("%s failed after %d attempts", label, max_retries)
    return False


async def post_qualification(payload: dict, max_retries: int = 1) -> bool:
    """POST the qualification result to the Express backend.

    Required env: BACKEND_URL, VOICE_AGENT_API_KEY.
    Silently no-ops (with a warning) if the key is missing so local test calls
    without a backend still work.

    max_retries defaults to 1 because this is usually called from shutdown
    where we have a tight time budget. For long-running non-shutdown
    callers, pass max_retries=3 explicitly.
    """
    if not VOICE_AGENT_API_KEY:
        logger.warning("VOICE_AGENT_API_KEY not set — skipping backend qualify POST")
        return False

    url = f"{BACKEND_URL}/api/voice/qualify"
    headers = {
        "Content-Type": "application/json",
        "X-Voice-API-Key": VOICE_AGENT_API_KEY,
    }
    return await _post_with_retry(url, payload, headers, "qualify POST", max_retries=max_retries)


async def post_lead_outcome(
    lead_id: str,
    outcome: str,
    reason: str | None = None,
    transcript: str | None = None,
    max_retries: int = 1,
) -> bool:
    """POST a non-scoring outcome to the Express backend.

    Used for calls that should NOT go through Gemini scoring or round-robin
    assignment because there isn't enough conversation to score:
        - "wrong_number"  : SIP refused / number invalid (set by dispatch.py)
        - "not_reachable" : call connected but lead spoke 0 turns (voicemail)
        - "incomplete"    : call connected, very few turns then hung up
        - "failed"        : technical failure (LiveKit / audio infra)

    The backend endpoint just updates lead.status and bumps callAttempts —
    it doesn't touch interestScore, interestLabel, or assignedAgentId. So if
    you re-dial the lead later it goes through the normal qualify path again.
    Returns True on success, False on failure.
    """
    if not VOICE_AGENT_API_KEY:
        logger.warning("VOICE_AGENT_API_KEY not set — skipping backend outcome POST")
        return False
    if not lead_id:
        logger.warning("post_lead_outcome called without lead_id — skipping")
        return False

    url = f"{BACKEND_URL}/api/voice/lead-outcome"
    headers = {
        "Content-Type": "application/json",
        "X-Voice-API-Key": VOICE_AGENT_API_KEY,
    }
    payload = {"leadId": lead_id, "outcome": outcome}
    if reason:
        payload["reason"] = reason
    if transcript:
        payload["transcript"] = transcript

    return await _post_with_retry(url, payload, headers, f"outcome POST ({outcome})", max_retries=max_retries)


async def post_call_cost(payload: dict, max_retries: int = 1) -> bool:
    """POST per-call meters to the Express backend so it can compute and
    persist the bill row.

    The agent doesn't know rates — it just reports raw meters from the
    ModelUsageCollector plus call duration. The backend applies the
    current pricing_config and writes a CallCost document.

    Required env: BACKEND_URL, VOICE_AGENT_API_KEY.
    Required payload fields: project_id, tenant_id, started_at, ended_at,
    duration_seconds, meters{}. lead_id is optional (null for test calls).
    """
    if not VOICE_AGENT_API_KEY:
        logger.warning("VOICE_AGENT_API_KEY not set — skipping call-cost POST")
        return False
    if not payload.get("project_id"):
        logger.warning("call-cost POST skipped: project_id missing from metadata")
        return False

    url = f"{BACKEND_URL}/api/voice/call-cost"
    headers = {
        "Content-Type": "application/json",
        "X-Voice-API-Key": VOICE_AGENT_API_KEY,
    }
    return await _post_with_retry(url, payload, headers, "call-cost POST", max_retries=max_retries)


def _extract_call_meters(session) -> tuple[dict, dict]:
    """Read the AgentSession's built-in usage aggregate and return
    (meters, models_used).

    `session.usage` returns an AgentSessionUsage with a `model_usage`
    list of STTModelUsage / TTSModelUsage / LLMModelUsage entries, one
    per (provider, model). We sum across entries by service type so a
    call that bounced between models still bills correctly.

    NOTE: a previous version read from a local ModelUsageCollector fed
    via the `session_usage_updated` event — that was a silent no-op
    because the event payload is a SessionUsageUpdatedEvent wrapper,
    not the per-metric AgentMetrics that ModelUsageCollector.collect()
    `isinstance`-checks for. Reading `session.usage` directly is the
    correct API per livekit-agents 1.5.x.
    """
    meters = {
        "stt_seconds": 0.0,
        "tts_chars": 0,
        "llm_input_tokens": 0,
        "llm_output_tokens": 0,
        # telephony_seconds is set separately from session duration; the
        # session aggregate doesn't track SIP minutes.
        "telephony_seconds": 0,
    }
    # Track per-service dominant model (the one with the most usage) so
    # the backend can flag if the agent is running a different model than
    # pricing_config expects.
    dominant = {"stt": ("", -1), "tts": ("", -1), "llm": ("", -1)}

    try:
        usage = getattr(session, "usage", None) if session else None
        entries = list(getattr(usage, "model_usage", None) or [])
    except Exception as e:
        logger.warning("session.usage read failed: %s", e)
        entries = []

    for entry in entries:
        kind = getattr(entry, "type", "")
        model = getattr(entry, "model", "") or ""
        if kind == "stt_usage":
            dur = float(getattr(entry, "audio_duration", 0.0) or 0.0)
            meters["stt_seconds"] += dur
            if dur > dominant["stt"][1]:
                dominant["stt"] = (model, dur)
        elif kind == "tts_usage":
            chars = int(getattr(entry, "characters_count", 0) or 0)
            meters["tts_chars"] += chars
            if chars > dominant["tts"][1]:
                dominant["tts"] = (model, chars)
        elif kind == "llm_usage":
            inp = int(getattr(entry, "input_tokens", 0) or 0)
            out = int(getattr(entry, "output_tokens", 0) or 0)
            meters["llm_input_tokens"] += inp
            meters["llm_output_tokens"] += out
            total = inp + out
            if total > dominant["llm"][1]:
                dominant["llm"] = (model, total)

    models_used = {
        "stt": dominant["stt"][0] or None,
        "tts": dominant["tts"][0] or None,
        "llm": dominant["llm"][0] or None,
    }
    return meters, models_used


# ── Lead profile tracking ─────────────────────────────────────────────────────
def _new_lead_profile(lead_name: str, preferred_language: str) -> dict:
    return {
        "name": lead_name,
        "preferred_language": preferred_language,
        "preferred_bhk": None, "budget": None, "timeline": None,
        "purpose": None, "family_size": None, "location_preference": None,
        "interest_level": None, "site_visit_willingness": None,
        "callback_time": None, "busy": False, "not_interested": False,
    }

def extract_lead_preferences(text: str, profile: dict) -> dict:
    if not text:
        return profile
    t = text.strip().lower()

    # BHK
    bhk_pattern = r"b\s*h\s*k|bhk|பிஹெச்கே|பிஹெச்பி|பி\.?\s*எச்\.?\s*கே?\.?|பீஎச்கே"
    if re.search(bhk_pattern, t):
        if re.search(r"\b2\b|ரெண்டு|இரண்டு", t):
            profile["preferred_bhk"] = "2 B H K"
        elif re.search(r"\b3\b|மூணு|மூன்று", t):
            profile["preferred_bhk"] = "3 B H K"
        elif re.search(r"\b4\b|நாலு|நான்கு", t):
            profile["preferred_bhk"] = "4 B H K"

    # Purpose
    if any(x in t for x in ["investment", "invest", "முதலீடு", "இன்வெஸ்ட்மெண்ட்"]):
        profile["purpose"] = "investment"
    elif any(x in t for x in ["self use", "own use", "family use", "stay", "live", "குடியிருக்க", "வசிக்க"]):
        profile["purpose"] = "self-use"

    # Interest
    if any(x in t for x in ["not interested", "வேண்டாம்", "interest இல்ல", "no interest"]):
        profile["interest_level"] = "not interested"
        profile["not_interested"] = True
    elif any(x in t for x in ["interested", "interest", "பார்க்கலாம்", "சொல்லுங்க", "okay tell me"]):
        profile["interest_level"] = "interested"

    # Busy
    if any(x in t for x in ["busy", "call later", "later", "இப்ப busy", "பிறகு பேசலாம்", "அப்புறம் பேசலாம்", "வேலைல இருக்கேன்"]):
        profile["busy"] = True

    # Site visit
    if any(x in t for x in ["site visit", "visit", "வரேன்", "பார்க்க வரேன்", "நேர்ல பாக்கலாம்"]):
        profile["site_visit_willingness"] = "positive"
    if any(x in t for x in ["site visit வேண்டாம்", "visit வேண்டாம்", "வர முடியாது"]):
        profile["site_visit_willingness"] = "negative"

    # Timeline
    for keys, value in [
        (["immediately", "immediate", "this month", "இந்த மாதம்"], "immediate"),
        (["next month", "அடுத்த மாதம்"], "next month"),
        (["6 months", "six months", "ஆறு மாதம்"], "6 months"),
        (["next year", "அடுத்த வருடம்"], "next year"),
    ]:
        if any(k in t for k in keys):
            profile["timeline"] = value
            break

    # Callback
    for keys, value in [
        (["evening", "மாலை"], "evening"),
        (["morning", "காலை"], "morning"),
        (["tomorrow", "நாளை"], "tomorrow"),
        (["weekend", "சனிக்கிழமை", "ஞாயிறு"], "weekend"),
    ]:
        if any(k in t for k in keys):
            profile["callback_time"] = value
            break

    # Location
    for loc in ["kelambakkam", "vandalur", "tambaram", "omr", "siruseri", "medavakkam"]:
        if loc in t:
            profile["location_preference"] = loc.title()

    return profile

def profile_summary(profile: dict) -> str:
    parts = []
    for key, label in [
        ("preferred_bhk", "BHK"), ("budget", "Budget"), ("timeline", "Timeline"),
        ("purpose", "Purpose"), ("interest_level", "Interest"),
        ("site_visit_willingness", "SiteVisit"), ("callback_time", "Callback"),
        ("location_preference", "Location"),
    ]:
        if profile.get(key):
            parts.append(f"{label}={profile[key]}")
    return ", ".join(parts) if parts else "No preferences captured yet"

def build_memory_context(profile: dict) -> str:
    return f"""
=== CURRENT LEAD STATE (updated in real-time) ===
- Preferred unit: {profile.get("preferred_bhk") or "unknown"}
- Budget: {profile.get("budget") or "unknown"}
- Timeline: {profile.get("timeline") or "unknown"}
- Purpose: {profile.get("purpose") or "unknown"}
- Interest level: {profile.get("interest_level") or "unknown"}
- Site visit willingness: {profile.get("site_visit_willingness") or "unknown"}
- Callback preference: {profile.get("callback_time") or "unknown"}

IMPORTANT: These are the lead's CURRENT preferences. If any value changed from the previous turn, the lead corrected themselves — use the CURRENT values only. Do not reference old preferences.
"""

# ── Tool-call-as-text sanitizer ───────────────────────────────────────────────
# Gemini 2.5 Flash Lite (and occasionally Flash) sometimes emits a function
# call as plain text — the Python-repr of the call — instead of as a proper
# function-call protocol part. When that happens, the text flows into the
# TTS layer and the lead hears the agent say something like
#   "book_site_visit visit_date equals 2026-04-12 visit_time equals 15:00"
# on the phone. Confirmed on a production call 2026-04-09.
#
# We defend against this in three layers:
#   1. Prompt rewording (done above in BOOKING SITE VISITS section) —
#      removes the literal "book_site_visit(...)" example text the LLM
#      was pattern-matching against.
#   2. Model upgrade (gemini-2.5-flash-lite → gemini-2.5-flash) — Flash is
#      much more reliable about emitting tool calls as protocol parts.
#   3. This sanitizer — the last line of defense. If either of the above
#      fails, we strip tool-call-looking text from the stream before it
#      reaches TTS. It's cheap (one regex search per chunk) and the false-
#      positive rate is effectively zero: normal Tamil/English sales chat
#      does not contain identifiers like `book_site_visit(` or `visit_date=`.
#
# The regex is intentionally narrow — it catches the exact tool names and
# argument names we defined on SalesAgent, plus a generic "identifier +
# `(` + `...=...` pattern" for safety.

_TOOL_NAMES = ("book_site_visit", "end_call")

# Any chunk containing one of these markers is treated as tool-call leakage
# and suppressed entirely. Markers chosen so they cannot appear in natural
# Chennai Tamil/English sales speech.
_TOOL_CALL_LEAK_PATTERNS = [
    # Exact tool names followed by an opening paren
    re.compile(rf"\b({'|'.join(_TOOL_NAMES)})\s*\("),
    # Any of our argument names used as kwargs
    re.compile(r"\b(visit_date|visit_time|reason|notes)\s*=\s*['\"]"),
    # The `+toolname(` format the transcript logger uses — defensive, in
    # case a debug line ever leaks into the text stream
    re.compile(rf"\+\s*({'|'.join(_TOOL_NAMES)})\s*\("),
]

# Gemini 2.5 Flash Lite sometimes emits chain-of-thought reasoning as text
# wrapped in parentheses — "(The user said X. Following the rules, I should
# Y. I will Z.)". TTS reads this as literal speech. We detect and strip it.
# Pattern: opening `(` followed by phrases like "The user", "Following",
# "I need to", "I will", "According to" — these never appear in natural
# Tamil/English sales speech inside parentheses.
_THINKING_LEAK_RE = re.compile(
    r"\("
    r"(?:The user|Following|I need to|I will|I should|According to|"
    r"the user's|Since |Now,? I|Based on|Let me|This is)"
    r"[^)]{20,}"  # at least 20 chars of reasoning
    r"\)",
    re.IGNORECASE | re.DOTALL,
)


def _looks_like_tool_call_text(text: str) -> bool:
    """True if this text chunk is function-call syntax or LLM thinking, not speakable content."""
    if not text:
        return False
    for pat in _TOOL_CALL_LEAK_PATTERNS:
        if pat.search(text):
            return True
    # Check for LLM thinking/reasoning leaked as text
    if _THINKING_LEAK_RE.search(text):
        return True
    return False


def _strip_tool_call_lines(text: str) -> str:
    """Remove tool-call leakage AND LLM thinking from `text`, keeping the rest.

    Two-stage salvage:
      1. If the text has newlines, drop any LINE containing leakage and
         keep the rest. Also strip any inline thinking blocks from
         surviving lines.
      2. If a surviving line still contains a tool-call marker, find the
         earliest marker and keep only the text before it.
    """
    if not text:
        return ""

    # Pre-pass: strip inline thinking blocks "(The user said X...)" from
    # the text regardless of line structure. This handles the case where
    # thinking is embedded mid-line, e.g. "Okay. (The user...) Here's the price."
    text = _THINKING_LEAK_RE.sub("", text).strip()
    if not text:
        return ""

    # Stage 1: line-level split.
    if "\n" in text:
        lines = [line for line in text.splitlines() if not _looks_like_tool_call_text(line)]
        joined = "\n".join(lines)
        if text.endswith("\n") and not joined.endswith("\n"):
            joined += "\n"
        text = joined
        if not text or not _looks_like_tool_call_text(text):
            return text

    # Stage 2: intra-line salvage for tool-call markers.
    first_marker_idx = len(text)
    for pat in _TOOL_CALL_LEAK_PATTERNS:
        m = pat.search(text)
        if m and m.start() < first_marker_idx:
            first_marker_idx = m.start()

    if first_marker_idx >= len(text):
        return text

    cut_at = -1
    for i in range(first_marker_idx - 1, -1, -1):
        if text[i] in ".!?\n":
            cut_at = i + 1
            break
    if cut_at <= 0:
        return ""
    return text[:cut_at].rstrip() + ("\n" if text[cut_at - 1] == "\n" else "")


async def _sanitize_text_stream(source: AsyncIterable):
    """Wrap an async text stream and drop tool-call-leak chunks.

    Works on both full-text chunks and streaming token chunks. Streaming
    tokens from Gemini arrive a few characters at a time, so a token like
    `book_` on its own is never flagged — we only flag once the full
    marker appears (e.g. `book_site_visit(`).

    Pass-through biased: chunks are yielded unchanged (preserving
    `TimedString` alignment metadata for the transcription path) unless
    they're caught in a rolling tool-call-prefix match.

    Key invariant — the "rolling tail" buffer:
    We maintain a running `tail` of the last HOLD_TAIL characters that
    HAVE ALREADY BEEN EMITTED. Each new chunk is first appended to
    `tail + chunk` and the combined string is checked against the tool-
    call patterns. That way a tool name split across 5 chunks like
    `bo` `ok_` `site_` `visit(` `visit_date='` is reconstructed across
    the chunk boundaries and caught on the last chunk.

    When we detect a complete or partial tool-call match, we DO NOT emit
    the chunk. We also retroactively scrub the tail from already-emitted
    content by putting recent pending chunks into a hold buffer. The
    downstream TTS engine buffers text by sentence anyway, so holding
    a few token chunks for 50-100ms has no perceptible audio impact.

    Works for both `tts_node` (plain `str` chunks) and `transcription_node`
    (`TimedString` subclasses of `str`).
    """
    # Hold-back window for tool-call-prefix detection. Sized to cover
    # the longest tool name ("book_site_visit" = 15 chars) + a small
    # margin for the opening paren. Larger values are safer but add
    # latency: at ~80 chars/sec streaming speed, each extra char of
    # hold-back adds ~12ms to TTS first-chunk delay. 64 was adding
    # ~800ms; 20 adds ~250ms — acceptable tradeoff.
    HOLD_TAIL = 20

    def window_is_suspicious(window: str) -> bool:
        """True if the rolling window has a complete or partial tool-call."""
        if _looks_like_tool_call_text(window):
            return True
        # Partial-match: does the window END with any prefix of a tool name?
        # We check prefixes length ≥ 4 to avoid flagging common words.
        for name in _TOOL_NAMES:
            for plen in range(4, len(name) + 1):
                if window.endswith(name[:plen]):
                    return True
        return False

    # `pending` holds chunks we can't emit yet because they might be part
    # of an in-flight tool call. We emit from the front of `pending` once
    # the rolling window has clearly resolved to non-leak text.
    pending: list = []
    # `window` = concatenated plain-string view of everything in `pending`.
    # We re-check this each step to decide whether to hold or flush.
    window = ""
    # When True, we've detected a tool-call marker and are dropping all
    # incoming chunks until we see the tool call's closing paren or a
    # newline. This handles the streaming-token case where the marker
    # `book_site_visit(` arrives on one chunk, then argument tokens
    # `visit_date=`, `'2026'`, `')'` arrive on subsequent chunks.
    # Without this poisoned state, only the chunk containing the first
    # marker gets scrubbed and the argument tail leaks through.
    #
    # Terminators: ONLY `)` and `\n`. We can't use `.!?` because a tool
    # call's arguments can legitimately contain them — e.g. `notes='...'`
    # or `notes='budget 90L, prefers OMR'`. `)` is the reliable end-of-
    # call marker; `\n` is a defensive backup.
    poisoned = False
    _POISON_TERMINATORS = set(")\n")

    async for chunk in source:
        if not chunk:
            continue

        if poisoned:
            # Scan the chunk for a terminator. Everything up to and
            # including the terminator is dropped. Anything AFTER the
            # terminator re-enters the normal flow.
            terminator_idx = -1
            for i, ch in enumerate(chunk):
                if ch in _POISON_TERMINATORS:
                    terminator_idx = i
                    break
            if terminator_idx < 0:
                # Whole chunk is still inside the tool call — drop it.
                continue
            # Found a terminator. Drop the poisoned prefix, exit the
            # poisoned state, and process the clean tail (if any) as
            # a fresh chunk.
            poisoned = False
            tail = chunk[terminator_idx + 1 :]
            if not tail:
                continue
            # Re-run this loop iteration's body on the clean tail below.
            chunk = tail  # type: ignore[assignment]

        # `chunk` may be a TimedString (str subclass) — str operations work.
        pending.append(chunk)
        window += chunk

        # Case 1: the full window contains a complete tool-call marker.
        # Salvage any clean lines before the marker (e.g. a legitimate
        # closing sentence on the line before the leaked call), drop the
        # rest, enter poisoned state, and reset. Emitting as a plain
        # string here loses TimedString alignment metadata for the
        # salvaged part, but the important thing is that the spoken
        # closing makes it through.
        if _looks_like_tool_call_text(window):
            salvaged = _strip_tool_call_lines(window)
            if salvaged:
                yield salvaged
            pending = []
            window = ""
            poisoned = True
            continue

        # Case 2: the tail of the window matches a partial tool-name
        # prefix. Hold everything and wait for more chunks — we can't
        # tell yet whether it's a real tool call or a word that starts
        # with "book" or "end".
        if window_is_suspicious(window):
            continue

        # Case 3: the window is clean. If it's shorter than HOLD_TAIL,
        # keep everything as lookahead and emit nothing yet. If it's
        # longer, emit the oldest chunks whose cumulative length is
        # ≤ (len(window) - HOLD_TAIL), preserving original chunk types.
        if len(window) <= HOLD_TAIL:
            continue
        emit_chars = len(window) - HOLD_TAIL
        emitted_chars = 0
        emit_count = 0
        for p in pending:
            if emitted_chars + len(p) > emit_chars:
                break
            emitted_chars += len(p)
            emit_count += 1
        for i in range(emit_count):
            yield pending[i]
        pending = pending[emit_count:]
        window = window[emitted_chars:]

    # End of stream — deal with anything still held back.
    if poisoned:
        # Tool call was never terminated — drop everything that's still
        # in flight and exit cleanly.
        return
    if pending:
        tail_text = "".join(str(p) for p in pending)
        if _looks_like_tool_call_text(tail_text):
            # Complete tool call at end-of-stream — scrub. If some of
            # the lines are clean (multi-line mixed case), salvage them.
            cleaned = _strip_tool_call_lines(tail_text)
            if cleaned:
                yield cleaned
        else:
            # No leak detected — flush held chunks unchanged, keeping
            # TimedString metadata intact on the transcription path.
            for p in pending:
                yield p


# ── Prewarm ────────────────────────────────────────────────────────────────────
def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

# ── Turn record for latency tracking ──────────────────────────────────────────
def _new_turn_record() -> dict:
    return {
        "user_final_at": None, "speech_id": None, "transcript": None,
        "language": None, "eou_delay": None, "transcription_delay": None,
        "llm_ttft": None, "llm_response": None, "tts_ttfb": None,
        "speaking_started_at": None, "speaking_ended_at": None,
    }

# ── Agent ──────────────────────────────────────────────────────────────────────
class SalesAgent(Agent):
    def __init__(
        self,
        lead_name: str,
        lang: dict,
        lead_profile: dict,
        cfg: dict,
        call_metadata: dict | None = None,
    ) -> None:
        self.lead_name = lead_name
        self.lang = lang
        self.lead_profile = lead_profile
        # Carries lead_id / admin_id / lead_phone / etc. so the
        # function tools (book_site_visit, end_call) can read them.
        self._call_metadata = call_metadata or {}
        # Set to True only after a SUCCESSFUL book_site_visit POST. Used by
        # end_call to refuse reason="site_visit_booked" when no booking
        # actually happened — the LLM was hallucinating "booked" responses
        # in earlier runs without ever calling the booking tool.
        self._visit_booked = False
        # Set to True once end_call starts executing. The tts_node checks
        # this and mutes any new speech — this prevents the LLM from
        # speaking a duplicate closing during the playout + drain delay
        # when the user says "Thank you" after the first closing already
        # played. Without this, the session is still active during the
        # ~4 second teardown window and the LLM responds to user input.
        self._call_ending = False
        # Booking-in-flight coordination. The LLM dispatches book_site_visit
        # and end_call as parallel function calls in the SAME response, so
        # end_call would race ahead and check _visit_booked before the POST
        # completed. _booking_in_progress flips to True when book_site_visit
        # starts; _booking_done is set after the POST returns (success or
        # fail). end_call awaits _booking_done before checking the flag.
        self._booking_in_progress = False
        self._booking_done = asyncio.Event()
        # Set by entrypoint() right after constructing the agent so end_call
        # can read state["last_agent_speech_at"] to decide whether the LLM
        # actually spoke a closing line. None during construction.
        self._call_state: dict | None = None
        # Set by entrypoint() right after add_shutdown_callback. end_call
        # invokes this eagerly so the transcript POST completes while we
        # still own the event loop — the LiveKit shutdown callback path
        # gets killed by the grace-window timer on the LLM-driven hangup.
        self._shutdown_handler = None
        self._shutdown_done = asyncio.Event()

        self._base_instructions = cfg.get("system_prompt") or "You are Karthik, a Casagrand sales executive."

        super().__init__(
            instructions=self._base_instructions,
            stt=sarvam.STT(
                language=lang["stt_language"],
                model="saaras:v3",
                mode="transcribe",
                sample_rate=STT_SAMPLE_RATE,
                high_vad_sensitivity=True,
                flush_signal=True,
            ),
            llm=google.LLM(
                # gemini-2.5-flash-lite is kept (vs upgrading to flash)
                # because the latency headroom matters more than the
                # ~2% hit in tool-call reliability. Flash-Lite does
                # occasionally emit tool calls as plain text (the Python-
                # repr of the call) instead of as protocol function-call
                # parts — we had a production call where audio went out
                # as "book_site_visit visit_date 2026-04-12". We defend
                # against that in the tts_node / transcription_node
                # overrides on this class (see _sanitize_text_stream),
                # which strip any tool-call-looking text chunks before
                # they reach TTS. The prompt rewrite (no `name(...)`
                # examples) is the first line of defense; the sanitizer
                # is the fallback for when the prompt fails.
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"),
                temperature=float(cfg.get("llm_temperature", 0.65)),
                max_output_tokens=int(cfg.get("llm_max_output_tokens", 180)),
            ),
            tts=sarvam.TTS(
                target_language_code=lang["tts_language"],
                model="bulbul:v3",
                speaker=lang["speaker"],
                speech_sample_rate=TTS_SAMPLE_RATE,
                min_buffer_size=TTS_MIN_BUFFER_SIZE,
                max_chunk_length=TTS_MAX_CHUNK_LENGTH,
                temperature=0.4,
                pace=1.25,
            ),
        )

    def update_memory(self):
        memory = build_memory_context(self.lead_profile)
        self._instructions = f"{self._base_instructions}\n{memory}"

    async def tts_node(
        self,
        text: AsyncIterable[str],
        model_settings: ModelSettings,
    ):
        """Safety net: strip tool-call-as-text leakage before TTS speaks it.
        Also timestamps the first sanitized chunk for latency tracking.

        Mute only NEW speech invocations after end_call has fired — do NOT
        cut the in-flight stream. When the LLM emits a closing line AND
        end_call in the same response, end_call flips _call_ending faster
        than the text flows through TTS. A mid-stream recheck would cut
        the closing mid-word; snapshotting at entry lets it finish, while
        still muting any truly new response (e.g. reply to a late "Thank
        you" from the user during teardown).
        """
        # Snapshot at entry. If end_call already fired BEFORE this tts_node
        # invocation even started, this is a new response — mute it.
        if self._call_ending:
            return

        async def _timed_sanitize(source: AsyncIterable[str]):
            first = True
            async for chunk in _sanitize_text_stream(source):
                # Do NOT re-check self._call_ending here — we committed to
                # playing this stream when we entered. Cutting out mid-
                # stream is what was silencing the closing line.
                if first:
                    first = False
                    cs = self._call_state
                    if cs:
                        cs["_sanitizer_first_emit_at"] = time.perf_counter()
                yield chunk

        async for frame in Agent.default.tts_node(
            self, _timed_sanitize(text), model_settings
        ):
            yield frame

    async def transcription_node(
        self,
        text: AsyncIterable[str],
        model_settings: ModelSettings,
    ):
        """Mirror the TTS sanitizer on the transcription path so the UI
        transcript also doesn't show leaked tool-call text. Without this,
        we fix the audio but the transcript shown to the admin still
        contains lines like `book_site_visit(visit_date='2026-04-12')`.
        """
        async for chunk in Agent.default.transcription_node(
            self, _sanitize_text_stream(text), model_settings
        ):
            yield chunk

    async def on_enter(self):
        await self.session.generate_reply(
            instructions=(
                "Start the call now. Say your STEP 1 opening greeting. "
                "Use your name, company, project name, location, and lowest "
                "starting price from PROJECT FACTS. Do NOT use any generic "
                "greeting like 'property interest இருக்கா' — go straight to "
                "the project hook with the specific price anchor."
            )
        )

    @function_tool
    async def book_site_visit(
        self,
        visit_date: str,
        visit_time: str,
        notes: str = "",
    ) -> str:
        """Book a site visit. Only call when you have BOTH a specific day AND time the lead said.

        Args:
            visit_date: ISO YYYY-MM-DD. Resolve relative dates to absolute.
            visit_time: 24-hour HH:MM. "11 AM" → "11:00", "5 PM" → "17:00".
            notes: Short context: BHK + budget + purpose.
        """
        logger.info(
            "[%s] LLM book_site_visit: date=%s time=%s notes=%r",
            _ts(), visit_date, visit_time, notes,
        )

        # Mark booking in flight BEFORE the first await — this is the
        # signal end_call uses to know it should wait for us. _booking_done
        # is reset here so end_call's wait() blocks until our finally
        # clause sets it again.
        self._booking_in_progress = True
        self._booking_done.clear()

        try:
            lead_id = (self._call_metadata or {}).get("lead_id")
            if not lead_id:
                logger.warning("[%s] book_site_visit called with no lead_id in metadata", _ts())
                return "booking failed: no lead context"

            if not VOICE_AGENT_API_KEY:
                logger.warning("[%s] VOICE_AGENT_API_KEY not set — cannot book visit", _ts())
                return "booking failed: backend not configured"

            url = f"{BACKEND_URL}/api/voice/book-visit"
            headers = {
                "Content-Type": "application/json",
                "X-Voice-API-Key": VOICE_AGENT_API_KEY,
            }
            payload = {
                "leadId": lead_id,
                "visitDate": visit_date,
                "visitTime": visit_time,
                "notes": notes or None,
            }
            try:
                timeout = aiohttp.ClientTimeout(total=10)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(url, json=payload, headers=headers) as resp:
                        body = await resp.text()
                        if resp.status >= 400:
                            logger.error(
                                "[%s] book-visit POST failed %s: %s",
                                _ts(), resp.status, body,
                            )
                            return f"booking failed: {resp.status}"
                        logger.info("[%s] book-visit POST ok: %s", _ts(), body)
            except Exception as e:
                logger.error("[%s] book-visit exception: %s", _ts(), e)
                return f"booking failed: {type(e).__name__}"

            # Mark booked. end_call(reason="site_visit_booked") checks this
            # AFTER awaiting _booking_done, so we set this BEFORE the event
            # to avoid a TOCTOU race.
            self._visit_booked = True

            return f"site visit booked for {visit_date} at {visit_time}"
        finally:
            # Always release end_call's wait, success or failure. Without
            # this end_call would deadlock if the booking POST raised.
            self._booking_in_progress = False
            self._booking_done.set()

    @function_tool
    async def end_call(self, reason: str) -> str:
        """End the call. Speak a closing line in the same response, then stop.

        Args:
            reason: One of: site_visit_booked, callback_scheduled, not_interested,
                lead_said_bye, wrong_person, do_not_call, busy_callback.
        """
        logger.info("[%s] LLM end_call: reason=%s", _ts(), reason)

        # Two-step booking enforcement: if book_site_visit is in flight when
        # end_call fires, the LLM dispatched both in the SAME response —
        # violating tool_policy.txt. The lead never hears the confirmation
        # ("booked for X, WhatsApp-ல address அனுப்புறேன், வேற doubt?") and the
        # call drops mid-thought. Reject before flipping _call_ending so the
        # next LLM turn can speak the confirmation and wait for the lead.
        if reason == "site_visit_booked" and self._booking_in_progress:
            logger.warning(
                "[%s] end_call(site_visit_booked) refused — book_site_visit "
                "dispatched in the same response (two-step violation)", _ts(),
            )
            return (
                "BLOCKED: you called book_site_visit and end_call in the same "
                "response. This drops the call before the lead hears the "
                "confirmation. Required flow: THIS turn, speak the "
                "confirmation — day+time + 'Address-ஐ WhatsApp-ல அனுப்புறேன்' + "
                "'வேற ஏதாவது doubt இருக்கா?'. Do NOT call end_call now. Wait "
                "for the lead's reply. Only on the NEXT turn, after they say "
                "'no/done/thanks/இல்ல/போதும்/ok/சரி', speak a short goodbye "
                "and THEN call end_call(reason='site_visit_booked')."
            )

        # Hallucination guard: in earlier runs the LLM ended calls with
        # reason="site_visit_booked" without ever calling book_site_visit,
        # leaving the lead with a fake "Saturday 11 AM-க்கு book பண்ணிட்டேன்"
        # but no calendar entry on the backend. Refuse the hangup if the
        # booking flag isn't set, and tell the LLM exactly what it needs
        # to do — the function-call return value goes back into the LLM's
        # context so it can self-correct.
        if reason == "site_visit_booked" and not self._visit_booked:
            logger.warning(
                "[%s] end_call(site_visit_booked) refused — book_site_visit "
                "was never called this session", _ts(),
            )
            return (
                "BLOCKED: cannot end with reason='site_visit_booked' because "
                "you have not called book_site_visit yet. You MUST first call "
                "book_site_visit(visit_date, visit_time, notes) with a "
                "specific day and time the lead actually agreed to. If the "
                "lead only said a vague yes without giving a day/time, ASK "
                "them for the day and time before booking. Do NOT call "
                "end_call again until book_site_visit has succeeded."
            )

        try:
            # ── Wait for any in-progress speech to settle BEFORE deciding ──
            # If the LLM is mid-response, we need to know what it actually
            # said before we can decide whether to force a closing. Wait
            # for current_speech to play out so conversation_item_added has
            # a chance to update last_agent_speech_text.
            #
            # Also capture whether the LLM was speaking when end_call ran:
            # if it was mid-speech, it already delivered its closing line
            # and a forced closing would just duplicate the goodbye.
            current = self.session.current_speech
            llm_was_speaking_on_entry = current is not None
            if current is not None:
                try:
                    await current.wait_for_playout()
                except Exception:
                    pass

            # Only NOW mute the TTS pipe. Any closing text the LLM emitted
            # in the same response as this end_call has already flowed
            # through tts_node and played out above. From here on, late
            # user input ("Thank you" during the drain) would trigger a new
            # LLM response — we mute that to avoid duplicate closings.
            self._call_ending = True
            if self._call_state:
                self._call_state["call_ending"] = True

            # ── Force a closing line if the LLM didn't speak one ──────────
            # Earlier runs showed the LLM calling end_call with a 1-2 word
            # ack ("OK", "Done") or nothing at all; the lead experienced an
            # abrupt mid-thought hangup. A later run showed the OPPOSITE
            # failure: the LLM spoke a proper 3-part closing AND emitted
            # leaked tool-call-as-text in the same turn. The latest item
            # was the short leaked text, so `last_agent_speech_text` was
            # short, `need_closing` fired, and a second closing played —
            # duplicating the goodbye on the phone.
            #
            # We defend by looking at CUMULATIVE sanitized speech in the
            # last 10 seconds instead of just the most recent item. A
            # real 3-part closing is 150-250 chars of combined items; a
            # leaked tool call that bypassed the sanitizer is < 40 chars.
            # Threshold of 50 chars safely discriminates between the two.
            now = time.perf_counter()
            last_speech = (self._call_state or {}).get("last_agent_speech_at", 0.0)
            seconds_since_speech = now - last_speech if last_speech else 999.0

            recent_window = (self._call_state or {}).get("recent_agent_speech", []) or []
            window_cutoff = now - 10.0
            recent_char_total = sum(n for (t, n) in recent_window if t >= window_cutoff)

            # Also keep the legacy single-item length around for the log.
            recent_text = (self._call_state or {}).get("last_agent_speech_text", "") or ""

            # Force closing only if ALL conditions hold: the LLM was NOT
            # mid-speech when end_call ran, total recent speech is short,
            # AND no speech happened recently. The LLM-was-speaking check
            # is the strongest defense against duplicate closings: if the
            # LLM emitted a closing line + end_call in the same response,
            # current_speech was non-None at entry and we already awaited
            # its playout — forcing another closing would just repeat the
            # goodbye on the phone.
            #
            # If booking succeeded, also trust the LLM's natural closing —
            # the system prompt instructs it to speak a 3-part closing
            # before calling end_call on a successful booking, and the
            # race where a leaked tool-call item overwrote the speech
            # tracker is already handled by _strip_tool_call_lines.
            booking_success = (
                reason == "site_visit_booked" and self._visit_booked
            )
            need_closing = (
                not llm_was_speaking_on_entry
                and not booking_success
                and recent_char_total < 50
                and seconds_since_speech > 5.0
            )

            if need_closing:
                logger.info(
                    "[%s] end_call: forcing closing — recent_char_total=%d, "
                    "last_item_len=%d, seconds_since_speech=%.1f",
                    _ts(), recent_char_total, len(recent_text), seconds_since_speech,
                )
                # Tailor the closing instructions to the reason so the line
                # actually fits the situation. Reasons that imply a positive
                # outcome get warm closings; refusal reasons get polite ones.
                closing_instructions_by_reason = {
                    "site_visit_booked": (
                        f"Speak a brief warm goodbye in the lead's language. "
                        f"The site visit was already confirmed in an earlier turn — "
                        f"do NOT re-confirm the day/time or re-mention the WhatsApp address. "
                        f"Just thank {self.lead_name} by name and say goodbye. One short sentence."
                    ),
                    "callback_scheduled": (
                        f"Speak a warm 2-part closing in the lead's language. "
                        f"Part 1: confirm the callback time. "
                        f"Part 2: thank {self.lead_name} by name and say goodbye."
                    ),
                    "lead_said_bye": (
                        f"Speak a brief warm goodbye in the lead's language. "
                        f"Thank {self.lead_name} by name. One short sentence."
                    ),
                    "not_interested": (
                        f"Speak a polite no-pressure closing in the lead's language. "
                        f"Thank {self.lead_name} for their time. One short sentence."
                    ),
                    "do_not_call": (
                        f"Speak a brief polite acknowledgement that you won't "
                        f"call again, in the lead's language. One short sentence."
                    ),
                }
                instructions = closing_instructions_by_reason.get(
                    reason,
                    f"Speak a brief polite goodbye in the lead's language. "
                    f"Thank {self.lead_name} by name. One short sentence.",
                )
                try:
                    await self.session.generate_reply(instructions=instructions)
                except Exception as e:
                    logger.warning("[%s] forced closing reply failed: %s", _ts(), e)

                # Wait for the FORCED closing to actually play out before
                # we delete the room. Without this second wait, the room
                # gets deleted while the closing TTS is still streaming.
                current = self.session.current_speech
                if current is not None:
                    try:
                        await current.wait_for_playout()
                    except Exception:
                        pass

            # Drain delay: wait_for_playout returns when the TTS frames are
            # queued/played to the audio source, but the SIP carrier still
            # needs ~1.5–2.0s of jitter buffer to actually transmit those
            # last frames over the phone line. Without this sleep the lead
            # hears the goodbye trailing off mid-syllable.
            await asyncio.sleep(2.0)

            # ── Eager shutdown invocation ────────────────────────────────
            # The add_shutdown_callback mechanism is unreliable on the
            # LLM-driven hangup path — after room.delete_room() fires, the
            # livekit-agents grace-window timer often kills the job process
            # before the shutdown callback gets scheduled on the event loop.
            # Confirmed in production: 8+ second gap between room deletion
            # and "job shutdown is taking too much time" with ZERO output
            # from _on_shutdown.
            #
            # By calling the handler HERE, we run the transcript POST and
            # Gemini scoring while we still own the event loop and aren't
            # fighting the grace-window timer. The add_shutdown_callback
            # remains as a backstop for the silence/hard-timeout watchdog
            # paths, but with an idempotency guard to prevent double-POST.
            shutdown_fn = getattr(self, "_shutdown_handler", None)
            if shutdown_fn is not None:
                try:
                    logger.info("[%s] end_call: invoking shutdown handler eagerly", _ts())
                    await shutdown_fn()
                except Exception as e:
                    logger.error(
                        "[%s] eager shutdown invocation failed: %s",
                        _ts(), e, exc_info=True,
                    )

            ctx = get_job_context()
            await ctx.api.room.delete_room(
                api.DeleteRoomRequest(room=ctx.room.name),
            )
        except Exception as e:
            logger.error("[%s] end_call failed to delete room: %s", _ts(), e)
        return f"call ended: {reason}"

# ── Entrypoint ─────────────────────────────────────────────────────────────────
async def entrypoint(ctx: JobContext):
    metadata = {}
    if ctx.job.metadata:
        try:
            metadata = json.loads(ctx.job.metadata)
        except Exception:
            pass

    lead_name = metadata.get("lead_name", "Sir")
    lead_phone = metadata.get("lead_phone", "local-test")
    preferred = metadata.get("preferred_language", "ta-IN")

    # admin_config comes from dispatch.py (which fetched it from
    # /api/voice/admin-config). It carries the company name, default
    # locations, voice selection, greeting, etc. — edited from the
    # frontend Settings → Company / Voice Config tabs.
    admin_config = metadata.get("admin_config") or {}
    admin_voice = admin_config.get("voice") or {}
    admin_company = admin_config.get("company") or {}

    if admin_voice.get("language"):
        preferred = admin_voice["language"]
    lang = get_language_config(preferred)

    # Apply admin voice selection on top of language defaults so the
    # speaker / pace from the Settings tab actually drives Sarvam TTS.
    if admin_voice.get("speaker"):
        lang = {**lang, "speaker": admin_voice["speaker"]}

    cfg = _load_config()
    # Inject company-level context into the system prompt so the agent
    # introduces itself with the admin's company name and offers the
    # admin's configured locations / property types instead of the
    # hardcoded "Casagrand" defaults from agent_config.json.
    company_name = admin_company.get("name") or "Casagrand"
    locations = admin_company.get("default_locations") or []
    property_types = admin_company.get("default_property_types") or []
    agent_display_name = admin_voice.get("agentName") or "Karthik"
    knowledge_text = (admin_config.get("knowledge") or "").strip()
    # Cap raised from 5000 → 20000 now that the backend runs Gemini
    # summarization on upload and returns a dense fact sheet (~2-3k chars
    # per PDF) instead of raw brochure text. A project with 2-3 supporting
    # PDFs fits comfortably under 20k, and Gemini 2.5 Flash handles it
    # with negligible TTFT impact (~50ms extra at the front of each turn).
    MAX_KNOWLEDGE_CHARS = 20000
    if len(knowledge_text) > MAX_KNOWLEDGE_CHARS:
        knowledge_text = knowledge_text[:MAX_KNOWLEDGE_CHARS] + "\n...[truncated]"

    # Project Facts — the authoritative structured facts (company name,
    # project name, location, BHK mix, pricing) the admin fills via the
    # Settings → Company → Project Facts form. This is the single source
    # of truth for the agent's intro, price quoting, and BHK qualification.
    # The queue-start gate on the backend refuses to dispatch if any of
    # these are missing, so by the time we get here they should be set.
    project_facts = admin_config.get("projectFacts") or {}
    pf_company = (project_facts.get("company_name") or "").strip()
    pf_project = (project_facts.get("project_name") or "").strip()
    pf_location = (project_facts.get("location") or "").strip()
    pf_bhk_types = project_facts.get("bhk_types") or []
    pf_pricing = project_facts.get("pricing") or []

    def _build_project_facts_block() -> str:
        if not pf_project:
            return ""
        lines = [
            "",
            "=== PROJECT FACTS (authoritative — always use these for company, project, pricing, BHK, location) ===",
            f"- Company: {pf_company or company_name}",
            f"- Project name: {pf_project}",
            f"- Location: {pf_location}",
        ]
        if pf_bhk_types:
            lines.append(f"- BHK types offered: {', '.join(pf_bhk_types)}")
        if pf_pricing:
            lines.append("- Pricing:")
            for row in pf_pricing:
                bhk = (row.get("bhk") or "").strip()
                lo = (row.get("min") or "").strip()
                hi = (row.get("max") or "").strip()
                if bhk and lo and hi:
                    lines.append(f"    • {bhk}: {lo} to {hi}")
        lines.append(
            "Speak prices in Tamil words (e.g. \"அறுபத்தி ஏழு லட்சம்\"), "
            "never in digits or English number words. If the lead asks "
            "about a BHK not listed above, say \"அது site visit-ல நம்ம "
            "team detailed-ஆ explain பண்ணும், வாங்க பாக்கலாம்.\""
        )
        return "\n".join(lines) + "\n"

    project_facts_block = _build_project_facts_block()

    # If Project Facts are filled, they override the legacy `company_name`
    # used everywhere else in this function (intro greeting log, etc.) so
    # the calling agent introduces itself with the right company even if
    # the legacy CompanyProfile.company_name wasn't updated.
    if pf_company:
        company_name = pf_company
    if pf_location and not locations:
        locations = [pf_location]

    base_prompt = cfg.get("system_prompt") or f"You are {agent_display_name}, a {company_name} sales executive."

    # ── Layer 3: PROJECT DATA (dynamic injection) ─────────────────────────────
    project_data_block = (
        f"\n\n=== COMPANY CONTEXT ===\n"
        f"- Company: {company_name}\n"
        f"- Your name: {agent_display_name}\n"
        f"- Property types: {', '.join(property_types) if property_types else 'apartment, villa, plot'}\n"
        f"- Locations: {', '.join(locations) if locations else 'Chennai metro'}\n"
        + project_facts_block
        + (
            f"\n=== PROJECT KNOWLEDGE (from admin-uploaded PDFs / notes) ===\n"
            f"Use the facts below for amenities, connectivity, specifications, "
            f"unit sizes, and any question the lead asks that isn't already covered "
            f"by PROJECT FACTS above. For pricing / project-name / location questions, "
            f"PROJECT FACTS wins. If the answer isn't in either block, say you'll check "
            f"and get back rather than inventing.\n"
            f"---\n{knowledge_text}\n---\n"
            if knowledge_text else ""
        )
    )

    # ── Layer 2: RULES (strict constraints, loaded from file) ─────────────────
    rules_path = Path(__file__).parent / "rules_prompt.txt"
    try:
        rules_block = "\n\n" + rules_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.warning("[%s] rules_prompt.txt not found — skipping rules layer", _ts())
        rules_block = ""

    # ── Layer 4: TOOL POLICY (loaded from file + today's date injected) ──────
    tool_policy_path = Path(__file__).parent / "tool_policy.txt"
    try:
        tool_policy_text = tool_policy_path.read_text(encoding="utf-8")
        tool_policy_block = (
            "\n\n"
            + tool_policy_text
            + f"\n\nToday is {datetime.now().strftime('%Y-%m-%d (%A)')}. "
            f"Resolve relative dates (tomorrow, next Sunday, etc.) from this.\n"
        )
    except FileNotFoundError:
        logger.warning("[%s] tool_policy.txt not found — skipping tool policy layer", _ts())
        tool_policy_block = ""

    # Final assembly: BEHAVIOR → DATA → RULES → TOOL POLICY
    full_prompt = base_prompt + project_data_block + rules_block + tool_policy_block
    cfg = {**cfg, "system_prompt": full_prompt}
    logger.info(
        "[%s] system_prompt length=%d chars (project_facts=%d chars, knowledge=%d chars)",
        _ts(), len(cfg["system_prompt"]), len(project_facts_block), len(knowledge_text),
    )

    logger.info("[%s] TRANSCRIPT_BACKUP_DIR resolves to: %s", _ts(), TRANSCRIPT_BACKUP_DIR.resolve())
    logger.info("[%s] ========== NEW CALL ==========", _ts())
    logger.info("[%s]   Lead     : %s", _ts(), lead_name)
    logger.info("[%s]   Phone    : ****%s", _ts(), lead_phone[-4:] if len(lead_phone) >= 4 else "****")
    logger.info("[%s]   Language : %s", _ts(), preferred)
    logger.info("[%s] ===============================", _ts())

    await ctx.connect()

    vad = ctx.proc.userdata["vad"]
    lead_profile = _new_lead_profile(lead_name, preferred)

    agent = SalesAgent(
        lead_name=lead_name,
        lang=lang,
        lead_profile=lead_profile,
        cfg=cfg,
        call_metadata=metadata,
    )

    session = AgentSession(
        vad=vad,
        turn_handling=TurnHandlingOptions(
            turn_detection=MultilingualModel(),
            endpointing={
                "min_delay": cfg.get("min_endpointing_delay", MIN_ENDPOINTING_DELAY),
                "max_delay": cfg.get("max_endpointing_delay", MAX_ENDPOINTING_DELAY),
            },
            interruption={
                "enabled": cfg.get("allow_interruptions", True),
                "min_duration": cfg.get("min_interruption_duration", 0.4),
                "min_words": cfg.get("min_interruption_words", 1),
            },
        ),
        preemptive_generation=cfg.get("preemptive_generation", False),
        aec_warmup_duration=cfg.get("aec_warmup_duration", 1.5),
    )

    usage_collector = ModelUsageCollector()
    
    transcript: list[dict] = []

    # ── Latency tracking ───────────────────────────────────────────────────
    state = {
        "latest_turn_id": 0,
        "active_speaking_turn_id": None,
        # Live agent state machine — set in _on_state. The silence watchdog
        # only counts silence when the agent is in "listening" state. While
        # the agent is "thinking" (LLM generating) or "speaking" (TTS playing
        # out), no nudge fires. This is more reliable than just checking
        # active_speaking_turn_id because there's a gap between LLM generation
        # finishing and TTS speaking starting where active_speaking_turn_id
        # is None but the agent is mid-turn.
        "agent_state": "initializing",
        # Silence watchdog tracking — see _silence_watchdog() below.
        # last_user_turn_at doubles as the silence baseline: it's reset both
        # when the user speaks AND when the agent finishes speaking, so the
        # countdown only counts true silence (no one is talking), never the
        # agent's own speech.
        "last_user_turn_at": time.perf_counter(),
        "last_prompt_at": time.perf_counter(),
        # Tracked separately so end_call can detect "the LLM never actually
        # said a closing line" and force-generate one before hanging up.
        # In this livekit-agents version `agent_speech_committed` does not
        # fire reliably (every SUMMARY shows reply=None), so we read these
        # from `conversation_item_added` instead, which IS firing.
        "last_agent_speech_at": 0.0,
        "last_agent_speech_text": "",
        # Rolling list of (timestamp, char_count) for agent text in the
        # last 10 seconds. Populated by _on_item (which sanitizes first
        # so tool-call leak text doesn't inflate the count). end_call
        # sums this to decide whether meaningful speech has happened
        # recently — more reliable than looking at just the latest item,
        # which can be a short/leaked trailing chunk in a multi-item turn.
        "recent_agent_speech": [],
        "silence_prompts_sent": 0,
        "call_ending": False,
        "silence_task": None,
        "hard_timeout_task": None,
    }
    # Hand the state dict to the agent so its function tools (end_call,
    # book_site_visit) can read live timestamps like last_agent_speech_at.
    agent._call_state = state

    turns: dict[int, dict] = {}
    speech_to_turn: dict[str, int] = {}

    def ensure_turn(turn_id: int) -> dict:
        if turn_id not in turns:
            turns[turn_id] = _new_turn_record()
        return turns[turn_id]

    def trim_old_turns(max_keep: int = 8) -> None:
        if len(turns) <= max_keep:
            return
        for old_id in sorted(turns.keys())[:-max_keep]:
            old = turns.pop(old_id, None)
            if old and old.get("speech_id"):
                speech_to_turn.pop(old["speech_id"], None)

    @session.on("user_input_transcribed")
    def _on_transcribed(ev):
        if not ev.is_final:
            return
        user_text = (ev.transcript or "").strip()
        if not user_text:
            return

        now = time.perf_counter()
        state["latest_turn_id"] += 1
        turn_id = state["latest_turn_id"]
        turn = ensure_turn(turn_id)
        turn["user_final_at"] = now
        turn["transcript"] = user_text
        turn["language"] = getattr(ev, "language", None)
        # Wall-clock latency tracking — set at each pipeline stage.
        # All measured relative to user_final_at so the log shows
        # cumulative ms from "user stopped talking" to each event.
        turn["_stt_received_at"] = now  # STT transcript arrived
        turn["_llm_first_token_at"] = None  # first LLM text chunk
        turn["_sanitizer_first_emit_at"] = None  # first chunk past sanitizer
        turn["_tts_first_audio_at"] = None  # agent_state → speaking

        # Reset silence watchdog — the lead just spoke, so the
        # nudge counter goes back to zero and the timer restarts.
        state["last_user_turn_at"] = now
        state["silence_prompts_sent"] = 0

        transcript.append({
            "role": "user",
            "text": user_text,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        extract_lead_preferences(user_text, lead_profile)

        logger.info("[%s] [turn=%s] USER_SAID: %r", _ts(), turn_id, user_text)
        logger.info("[%s] [turn=%s] PROFILE: %s", _ts(), turn_id, profile_summary(lead_profile))

        trim_old_turns()
        agent.update_memory()
        _persist_progressive()

    @session.on("agent_speech_committed")
    def _on_committed(ev):
        text = getattr(ev, "content", None) or getattr(ev, "text", None) or ""
        turn_id = state["latest_turn_id"]
        turn = ensure_turn(turn_id)
        turn["llm_response"] = text

        transcript.append({
            "role": "agent",
            "text": text,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        # Mark that the agent just said something. end_call uses this to
        # decide whether to force-generate a closing line — if no agent
        # speech has happened in the last few seconds, the LLM is calling
        # end_call without saying anything, and we need to force a goodbye
        # before deleting the room.
        state["last_agent_speech_at"] = time.perf_counter()

        logger.info("[%s] [turn=%s] AGENT: %r", _ts(), turn_id, text)

    # `conversation_item_added` is the canonical livekit-agents event for
    # both user and agent turns. We listen to this in addition to the
    # user_input_transcribed / agent_speech_committed pair above because
    # in some plugin/version combos `agent_speech_committed` does not fire
    # with a usable text payload (only the user side gets persisted), and
    # the lead.callTranscript ends up being a one-sided "User: ..." log.
    # Using both is fine — the shutdown writer dedupes by exact text match.
    @session.on("conversation_item_added")
    def _on_item(ev):
        try:
            item = getattr(ev, "item", None) or ev
            role = getattr(item, "role", None)
            text = getattr(item, "text_content", None) or getattr(item, "content", None) or ""
            if isinstance(text, list):
                text = " ".join(str(t) for t in text if t)
            text = (text or "").strip()
            if not role or not text:
                return
            if role not in ("user", "assistant", "agent"):
                return
            norm_role = "user" if role == "user" else "agent"

            # Strip leaked tool-call syntax from the agent text BEFORE
            # it lands in the transcript or the last_agent_speech_* state.
            # conversation_item_added fires with the raw LLM output — so
            # if the LLM emitted `book_site_visit(visit_date=...)` as a
            # text part, we see it here. We want (a) the transcript to
            # show only spoken content, and (b) the end_call closing
            # heuristic to see only the length of real speech, not the
            # length of leaked protocol text.
            if norm_role == "agent":
                cleaned = _strip_tool_call_lines(text)
                cleaned = cleaned.strip()
                if not cleaned:
                    # Nothing real was spoken in this item — likely pure
                    # tool-call leakage. Skip it entirely (don't append
                    # to transcript, don't bump last_agent_speech_*).
                    logger.info(
                        "[%s] AGENT_ITEM_DROPPED (pure tool-call leak): %r",
                        _ts(), text,
                    )
                    return
                text = cleaned

            transcript.append({
                "role": norm_role,
                "text": text,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

            # Track the latest agent text + timestamp so end_call can decide
            # whether the LLM actually said a closing line. Multi-item turns
            # (a real closing + a leaked tool call in the same response) used
            # to overwrite last_agent_speech_text with the short/empty last
            # item and trip the `need_closing` heuristic, producing a
            # duplicated closing. Now we:
            #   1. Skip items that are pure tool-call leakage (above).
            #   2. Append rather than overwrite, so a multi-item turn
            #      accumulates its total spoken length into
            #      `recent_agent_speech_chars`, which end_call uses as a
            #      more reliable "did something meaningful get said" check.
            if norm_role == "agent":
                now_ts = time.perf_counter()
                state["last_agent_speech_at"] = now_ts
                state["last_agent_speech_text"] = text

                # Latency: stamp first LLM text arrival for this turn.
                tid = state.get("latest_turn_id", 0)
                turn = turns.get(tid)
                if turn and turn.get("_llm_first_token_at") is None:
                    turn["_llm_first_token_at"] = now_ts

                # Rolling 10-second window of accumulated spoken chars.
                window = state.setdefault("recent_agent_speech", [])
                window.append((now_ts, len(text)))
                cutoff = now_ts - 10.0
                state["recent_agent_speech"] = [
                    (t, n) for (t, n) in window if t >= cutoff
                ]
                logger.info("[%s] AGENT_TEXT: %r", _ts(), text)
            _persist_progressive()
        except Exception as e:
            logger.warning("conversation_item_added handler failed: %s", e)

    @session.on("agent_speech_interrupted")
    def _on_interrupted(ev):
        turn_id = state.get("active_speaking_turn_id", state["latest_turn_id"])
        logger.warning("[%s] [turn=%s] INTERRUPTED", _ts(), turn_id)

    @session.on("session_usage_updated")
    def _on_usage(ev):
        try:
            usage_collector.collect(ev)
        except Exception:
            pass

        metric_type = getattr(ev, "type", None)
        speech_id = getattr(ev, "speech_id", None)

        if metric_type == "eou_metrics":
            turn_id = state["latest_turn_id"]
            if turn_id == 0:
                return
            turn = ensure_turn(turn_id)
            turn["speech_id"] = speech_id
            turn["eou_delay"] = float(getattr(ev, "end_of_utterance_delay", 0.0) or 0.0)
            turn["transcription_delay"] = float(getattr(ev, "transcription_delay", 0.0) or 0.0)
            if speech_id:
                speech_to_turn[speech_id] = turn_id

        elif metric_type == "llm_metrics":
            turn_id = speech_to_turn.get(speech_id, state["latest_turn_id"])
            if turn_id == 0:
                return
            turn = ensure_turn(turn_id)
            if speech_id and not turn.get("speech_id"):
                turn["speech_id"] = speech_id
                speech_to_turn[speech_id] = turn_id
            turn["llm_ttft"] = float(getattr(ev, "ttft", 0.0) or 0.0)

        elif metric_type == "tts_metrics":
            turn_id = speech_to_turn.get(speech_id, state["latest_turn_id"])
            if turn_id == 0:
                return
            turn = ensure_turn(turn_id)
            if speech_id and not turn.get("speech_id"):
                turn["speech_id"] = speech_id
                speech_to_turn[speech_id] = turn_id
            turn["tts_ttfb"] = float(getattr(ev, "ttfb", 0.0) or 0.0)

    @session.on("agent_state_changed")
    def _on_state(ev):
        now = time.perf_counter()

        # Mirror the live state machine into our state dict so the silence
        # watchdog can branch on it (see _silence_watchdog). Even unknown
        # states like "thinking" / "initializing" get stored — anything
        # other than "listening" pauses the silence countdown.
        new_state = getattr(ev, "new_state", None)
        if new_state:
            state["agent_state"] = new_state

        if ev.new_state == "speaking":
            speech_id = session.current_speech.id if session.current_speech is not None else None
            turn_id = speech_to_turn.get(speech_id, state["latest_turn_id"])
            state["active_speaking_turn_id"] = turn_id
            turn = ensure_turn(turn_id)
            turn["speaking_started_at"] = now
            turn["_tts_first_audio_at"] = now
            if speech_id and not turn.get("speech_id"):
                turn["speech_id"] = speech_id
                speech_to_turn[speech_id] = turn_id

            # ── Tight wall-clock latency breakdown ──────────────────────
            # Each delta is measured from user_final_at (user stopped
            # talking) to the respective pipeline stage, in milliseconds.
            # This is independent of the SDK's metric events (which were
            # returning 0.0 in livekit-agents 1.5.1).
            base = turn.get("user_final_at")
            if base:
                stt_ms = ((turn.get("_stt_received_at") or base) - base) * 1000
                llm_ms = ((turn.get("_llm_first_token_at") or now) - base) * 1000
                san_ms = ((state.get("_sanitizer_first_emit_at") or now) - base) * 1000
                tts_ms = (now - base) * 1000
                wall_ms = tts_ms  # total user-stop → first-audio

                # Also compute per-stage deltas (not cumulative)
                eou_to_llm = llm_ms - stt_ms  # EOU decision + LLM queue time
                llm_to_san = san_ms - llm_ms  # LLM TTFT + sanitizer buffer
                san_to_tts = tts_ms - san_ms  # TTS synthesis time

                logger.info(
                    "[%s] [turn=%s] LATENCY BREAKDOWN (ms): "
                    "stt=%d → llm_first=%d (+%d eou+llm) → sanitizer=%d (+%d hold) → tts_audio=%d (+%d synth) | WALL=%dms",
                    _ts(), turn_id,
                    int(stt_ms), int(llm_ms), int(eou_to_llm),
                    int(san_ms), int(llm_to_san),
                    int(tts_ms), int(san_to_tts),
                    int(wall_ms),
                )
                if wall_ms > 3000:
                    logger.warning("[%s] [turn=%s] SLOW TURN: %dms", _ts(), turn_id, int(wall_ms))
            else:
                logger.info("[%s] [turn=%s] LATENCY: wall=N/A (opening turn)", _ts(), turn_id)

        elif ev.old_state == "speaking" and ev.new_state == "listening":
            turn_id = state.get("active_speaking_turn_id")
            # Reset the silence baseline NOW that the agent has stopped
            # talking. Without this, _silence_watchdog would see "user
            # hasn't spoken in N seconds" where N includes however long
            # the agent just spoke for, and immediately fire a "hello?
            # கேட்குதா?" nudge right after the agent's own response.
            state["last_user_turn_at"] = now
            state["last_prompt_at"] = now
            state["last_agent_speech_at"] = now
            if not turn_id:
                state["active_speaking_turn_id"] = None
                return
            turn = ensure_turn(turn_id)
            if turn.get("speaking_started_at"):
                playout = now - turn["speaking_started_at"]
                logger.info("[%s] [turn=%s] SUMMARY: said=%r reply=%r profile=%s playout=%.1fs",
                            _ts(), turn_id,
                            turn.get("transcript", ""),
                            turn.get("llm_response", ""),
                            profile_summary(lead_profile),
                            playout)
                turn["speaking_started_at"] = None
            state["active_speaking_turn_id"] = None

    # ── Hangup helpers ─────────────────────────────────────────────────────
    async def _hangup(reason: str) -> None:
        """Idempotent room delete. Used by both watchdogs (silence, hard
        timeout). The LLM-driven hangup goes through SalesAgent.end_call,
        which deletes the room directly — but it sets call_ending via the
        shutdown callback, so the watchdogs exit cleanly there too."""
        if state["call_ending"]:
            return
        state["call_ending"] = True
        logger.info("[%s] Hanging up: %s", _ts(), reason)
        # Run shutdown eagerly before deleting the room — same reason as
        # end_call: the add_shutdown_callback path gets killed by the
        # grace-window timer on some livekit-agents versions, leaving the
        # transcript un-POSTed. By invoking here, we run the critical work
        # while we still own the event loop.
        try:
            logger.info("[%s] _hangup: invoking shutdown handler eagerly", _ts())
            await _on_shutdown()
        except Exception as e:
            logger.error(
                "[%s] eager shutdown from _hangup failed: %s",
                _ts(), e, exc_info=True,
            )
        try:
            await ctx.api.room.delete_room(
                api.DeleteRoomRequest(room=ctx.room.name),
            )
        except Exception as e:
            logger.error("[%s] room.delete_room failed: %s", _ts(), e)

    async def _silence_watchdog() -> None:
        """Watch for user silence. Send up to MAX_SILENCE_PROMPTS gentle
        nudges, then hang up. Resets implicitly via _on_transcribed which
        zeroes silence_prompts_sent on every user turn."""
        try:
            while not state["call_ending"]:
                await asyncio.sleep(1.0)

                # Don't count silence unless the agent is actually waiting
                # for the user. Any other state — "thinking" (LLM generating),
                # "speaking" (TTS playing out), "initializing" — means the
                # agent is mid-turn and the user has nothing to respond to.
                # This is more reliable than `active_speaking_turn_id`, which
                # is only set during TTS playout and misses the LLM-thinking
                # gap between user speech and agent speech.
                if state.get("agent_state") != "listening":
                    continue
                # Belt and braces: also skip if there's a current SpeechHandle
                # in flight (queued but not yet at "speaking" state).
                if session.current_speech is not None:
                    continue
                # Don't count silence while the agent is currently speaking
                # (its own audio isn't "the lead being quiet").
                if state.get("active_speaking_turn_id") is not None:
                    continue
                # Don't count before the lead has said anything at all —
                # let them take their time after picking up.
                if state["latest_turn_id"] == 0:
                    continue

                prompts_sent = state["silence_prompts_sent"]
                last_event = max(state["last_user_turn_at"], state["last_prompt_at"])
                elapsed = time.perf_counter() - last_event

                threshold = SILENCE_FIRST_DELAY if prompts_sent == 0 else SILENCE_FOLLOWUP_DELAY
                if elapsed < threshold:
                    continue

                if prompts_sent >= MAX_SILENCE_PROMPTS:
                    logger.info(
                        "[%s] Silence %.1fs after %d nudges — hanging up",
                        _ts(), elapsed, prompts_sent,
                    )
                    await _hangup("silence_timeout")
                    return

                nudge_num = prompts_sent + 1
                state["silence_prompts_sent"] = nudge_num
                state["last_prompt_at"] = time.perf_counter()
                logger.info(
                    "[%s] Silence %.1fs — sending nudge %d/%d",
                    _ts(), elapsed, nudge_num, MAX_SILENCE_PROMPTS,
                )
                try:
                    await session.generate_reply(
                        instructions=(
                            f"The lead has gone quiet for {elapsed:.0f} seconds. "
                            f"This is silence nudge {nudge_num} of {MAX_SILENCE_PROMPTS}. "
                            f"In the lead's language, very briefly check if they "
                            f"can hear you (e.g. 'Hello? கேட்குதா?'). One short "
                            f"sentence only — do NOT start a new pitch."
                        )
                    )
                except Exception as e:
                    logger.warning("[%s] silence nudge failed: %s", _ts(), e)
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.error("[%s] silence watchdog crashed: %s", _ts(), e)

    async def _hard_timeout_watchdog() -> None:
        """Force-hangup after HARD_CALL_TIMEOUT seconds regardless of state.
        Defends against runaway sessions stuck in a loop."""
        try:
            await asyncio.sleep(HARD_CALL_TIMEOUT)
            if not state["call_ending"]:
                logger.warning(
                    "[%s] Hard call timeout (%.0fs) — hanging up",
                    _ts(), HARD_CALL_TIMEOUT,
                )
                await _hangup("hard_timeout")
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.error("[%s] hard timeout watchdog crashed: %s", _ts(), e)

    # Stable per-call filename so progressive saves OVERWRITE the same file
    # rather than spewing a new timestamped file on every turn. Bound at
    # entrypoint start (not at module load) because lead_id only becomes
    # known once metadata is parsed.
    call_started_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # Datetime form of the same moment — used by the cost POST in the
    # shutdown handler. This is "agent-active duration", which slightly
    # over-counts vs SIP-billed seconds (includes the participant-wait
    # window, usually <5s). For Vobiz's per-started-minute billing the
    # rounding absorbs this discrepancy entirely.
    call_started_dt = datetime.now(timezone.utc)

    def _save_transcript_to_disk(lead_id: str, transcript_text: str) -> None:
        """Write transcript to a local backup file as a safety net. Uses a
        stable per-call filename so progressive saves across a single call
        overwrite rather than pile up."""
        try:
            TRANSCRIPT_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
            safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", lead_id or "unknown")
            path = TRANSCRIPT_BACKUP_DIR / f"{safe_id}_{call_started_at}.txt"
            path.write_text(transcript_text, encoding="utf-8")
        except Exception as e:
            logger.error("[%s] Transcript disk backup failed (dir=%s): %s",
                         _ts(), TRANSCRIPT_BACKUP_DIR, e)

    def _persist_progressive() -> None:
        """Write current transcript to disk. Called after every user/agent
        turn so a crash at any point leaves the latest state on disk."""
        lead_id = metadata.get("lead_id")
        text = _build_transcript_text()
        if text:
            _save_transcript_to_disk(lead_id, text)

    def _build_transcript_text() -> str:
        """Build deduped transcript text from the in-memory transcript list
        plus session history fallback. Can be called at any point during
        the call (participant disconnect, shutdown, etc.)."""
        # Pull any remaining items from session history as a fallback.
        try:
            history_items = getattr(session.history, "items", None) if session else None
            if history_items:
                for it in history_items:
                    role = getattr(it, "role", None)
                    text = getattr(it, "text_content", None) or getattr(it, "content", None) or ""
                    if isinstance(text, list):
                        text = " ".join(str(t) for t in text if t)
                    text = (text or "").strip()
                    if not role or not text or role not in ("user", "assistant", "agent"):
                        continue
                    norm_role = "user" if role == "user" else "agent"
                    transcript.append({
                        "role": norm_role,
                        "text": text,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })
        except Exception as e:
            logger.warning("session.history fallback failed: %s", e)

        # Dedupe by (role, text) preserving original order.
        seen = set()
        deduped: list[dict] = []
        for msg in transcript:
            key = (msg["role"], msg["text"])
            if key in seen:
                continue
            seen.add(key)
            deduped.append(msg)

        return "\n".join(
            f"{'Agent' if msg['role'] == 'agent' else 'User'}: {msg['text']}"
            for msg in deduped
        )

    async def _on_shutdown():
        # ── Idempotency guard ──────────────────────────────────────────
        # This handler is now invoked from TWO places:
        #   1. Eagerly by end_call / _hangup, before room.delete_room()
        #   2. By ctx.add_shutdown_callback (the backstop path)
        # We only want to run it once. Without this guard we'd POST the
        # transcript twice and race on the Gemini scoring.
        if agent._shutdown_done.is_set():
            logger.info(
                "[%s] _on_shutdown already ran — skipping duplicate invocation",
                _ts(),
            )
            return

        # ── Diagnostic entry/exit markers ──────────────────────────────
        # If ENTERED doesn't show in the logs, the callback isn't firing.
        # If ENTERED shows but EXITED doesn't, something in between is
        # hanging or crashing silently. Flushes force buffered output
        # before the process is killed by LiveKit's grace-window timer.
        logger.info("[%s] >>>>> _on_shutdown ENTERED <<<<<", _ts())
        _flush_logs()
        try:
            # Snapshot the turn count first — once shutdown begins, the session
            # objects can be torn down and reading state["latest_turn_id"] later
            # could race with cleanup callbacks. We branch on this value to decide
            # whether the call had enough conversation to be worth scoring.
            turn_count = state["latest_turn_id"]

            # Stop the watchdogs immediately so they don't try to send a nudge
            # or POST anything mid-shutdown.
            state["call_ending"] = True
            for key in ("silence_task", "hard_timeout_task"):
                task = state.get(key)
                if task and not task.done():
                    task.cancel()

            logger.info("[%s] ===== CALL ENDED =====", _ts())
            logger.info("[%s]   Lead: %s | Turns: %d", _ts(), lead_name, turn_count)
            logger.info("[%s]   Profile: %s", _ts(), json.dumps(
                {k: v for k, v in lead_profile.items() if v and k != "name"}, ensure_ascii=False))
            logger.info("[%s] =====================", _ts())
            _flush_logs()

            lead_id = metadata.get("lead_id")
            admin_id = metadata.get("admin_id")

            # ── Build transcript text up-front ───────────────────────────────
            transcript_text = _build_transcript_text()
            logger.info("[%s] Transcript built: %d chars", _ts(), len(transcript_text or ""))

            # ── Safety net: persist to disk BEFORE any backend call ──────────
            # If the process is killed or all POSTs fail, this file survives.
            if transcript_text:
                _save_transcript_to_disk(lead_id, transcript_text)
                logger.info("[%s] Transcript disk save complete", _ts())
            _flush_logs()

            # ── Branch 1: zero user turns → not_reachable ────────────────────
            if turn_count == 0:
                logger.info("[%s] No user turns — marking lead as not_reachable", _ts())
                try:
                    await asyncio.wait_for(
                        post_lead_outcome(
                            lead_id,
                            "not_reachable",
                            reason="no user audio captured",
                            transcript=transcript_text or "No transcript available",
                        ),
                        timeout=5.0,
                    )
                except asyncio.TimeoutError:
                    logger.error("[%s] not_reachable POST timed out", _ts())
                except Exception as e:
                    logger.error("[%s] not_reachable POST failed: %s", _ts(), e)
                return

            # ── Branch 2: 1..(N-1) short turns → incomplete ──────────────────
            if turn_count < INCOMPLETE_TURN_THRESHOLD:
                logger.info(
                    "[%s] Only %d user turns (< %d) — marking incomplete (retryable)",
                    _ts(), turn_count, INCOMPLETE_TURN_THRESHOLD,
                )
                try:
                    await asyncio.wait_for(
                        post_lead_outcome(
                            lead_id,
                            "incomplete",
                            reason=f"only {turn_count} user turns before hangup",
                            transcript=transcript_text or "No transcript available",
                        ),
                        timeout=5.0,
                    )
                except asyncio.TimeoutError:
                    logger.error("[%s] incomplete POST timed out", _ts())
                except Exception as e:
                    logger.error("[%s] incomplete POST failed: %s", _ts(), e)
                return

            # ── Branch 3: enough conversation → score normally ───────────────
            # CRITICAL ORDERING: POST the transcript to the backend FIRST with
            # a placeholder score, BEFORE calling Gemini. If Gemini hangs or
            # the shutdown grace window (~10s) kills us mid-call, the backend
            # still has the transcript. The final POST updates the score.
            merged_profile = {k: v for k, v in lead_profile.items() if k != "name"}

            # Initial POST — transcript + keyword profile, placeholder score.
            # Tight 5s timeout so we keep budget for Gemini.
            logger.info("[%s] Starting initial transcript POST...", _ts())
            _flush_logs()
            initial_posted = False
            try:
                initial_posted = await asyncio.wait_for(
                    post_qualification({
                        "leadId": lead_id,
                        "adminId": admin_id,
                        "phone": lead_phone,
                        # Placeholder score 1 (not 0) because the backend
                        # validator requires 1..5. We pass partial=True so
                        # the backend knows this is a stub and the real
                        # score comes in the final POST below.
                        "interestScore": 1,
                        "transcript": transcript_text,
                        "summary": profile_summary(lead_profile),
                        "profile": merged_profile,
                        "handoffReason": None,
                        "partial": True,  # backend flag: score pending
                    }),
                    timeout=5.0,
                )
                logger.info("[%s] Initial transcript POST ok=%s", _ts(), initial_posted)
            except asyncio.TimeoutError:
                logger.error("[%s] Initial transcript POST timed out — relying on disk backup", _ts())
            except Exception as e:
                logger.error("[%s] Initial transcript POST failed: %s", _ts(), e)
            _flush_logs()

            # Gemini scoring + profile extraction. Budget: 6s for scoring
            # (raised from 4s — cold connections were timing out), 4s for
            # profile extraction. Default to 1 (not 0) on failure because
            # the backend validator requires interestScore ∈ 1..5.
            score = 1
            try:
                score = await asyncio.wait_for(
                    evaluate_interest_score(transcript_text), timeout=6.0,
                )
                logger.info("[%s] GEMINI INTEREST SCORE: %d", _ts(), score)
            except asyncio.TimeoutError:
                logger.warning("[%s] Gemini scoring timed out — using score=1", _ts())
                score = 1
            except Exception as e:
                logger.warning("[%s] Gemini scoring failed: %s — using score=1", _ts(), e)
                score = 1

            try:
                extracted = await asyncio.wait_for(
                    extract_profile_with_gemini(transcript_text), timeout=4.0,
                )
                for k, v in (extracted or {}).items():
                    if v is None or v == "":
                        continue
                    merged_profile[k] = v
            except asyncio.TimeoutError:
                logger.warning("[%s] Gemini profile extraction timed out", _ts())
            except Exception as e:
                logger.warning("[%s] Gemini profile extraction failed: %s", _ts(), e)
            _flush_logs()

            # Clamp score to backend's required 1..5 range. Belt and
            # braces — evaluate_interest_score should never return out
            # of range, but a bad Gemini response once caused a 400.
            safe_score = max(1, min(5, int(score)))
            if safe_score != score:
                logger.warning(
                    "[%s] score %d was out of range — clamped to %d",
                    _ts(), score, safe_score,
                )
            logger.info("[%s] Starting final qualify POST with score=%d...", _ts(), safe_score)
            try:
                await asyncio.wait_for(
                    post_qualification({
                        "leadId": lead_id,
                        "adminId": admin_id,
                        "phone": lead_phone,
                        "interestScore": safe_score,
                        "transcript": transcript_text,
                        "summary": profile_summary(lead_profile),
                        "profile": merged_profile,
                        "handoffReason": "ai_qualified" if safe_score >= 3 else None,
                        "partial": False,
                    }),
                    timeout=5.0,
                )
                logger.info("[%s] Final qualify POST complete", _ts())
            except asyncio.TimeoutError:
                logger.error("[%s] Final qualify POST timed out", _ts())
            except Exception as e:
                logger.error("[%s] Final qualify POST failed: %s", _ts(), e)
            _flush_logs()

            # Legacy Mongo logging for site-visit-interested leads.
            if safe_score >= 4:
                try:
                    document = {
                        "lead_name": lead_name,
                        "lead_phone": lead_phone,
                        "profile_data": lead_profile,
                        "interest_score": safe_score,
                        "call_timestamp": datetime.now(timezone.utc).isoformat(),
                        "status": "Site Visit Requested",
                    }
                    await asyncio.wait_for(
                        site_visit_collection.insert_one(document),
                        timeout=3.0,
                    )
                    logger.info("[%s] Saved hot/warm lead %s to MongoDB", _ts(), lead_name)
                except asyncio.TimeoutError:
                    logger.warning("[%s] legacy Mongo save timed out", _ts())
                except Exception as e:
                    logger.warning("[%s] legacy Mongo save failed: %s", _ts(), e)
        except Exception as e:
            logger.error("[%s] _on_shutdown crashed: %s", _ts(), e, exc_info=True)
        finally:
            # ── Cost POST ────────────────────────────────────────────────
            # Always settle the call cost, even if scoring crashed or the
            # call ended in a not_reachable / incomplete branch above. The
            # bill exists regardless of whether the lead qualified.
            #
            # Wrapped in its own try so any failure here can't prevent
            # _shutdown_done.set() from running below.
            try:
                project_id = metadata.get("project_id")
                admin_id = metadata.get("admin_id")
                if project_id and admin_id:
                    meters, models_used = _extract_call_meters(session)
                    ended_dt = datetime.now(timezone.utc)
                    duration_sec = max(0.0, (ended_dt - call_started_dt).total_seconds())
                    # Telephony bills on SIP-connected time. We don't have a
                    # SIP-level disconnect timestamp here, so use call duration
                    # — close enough since the participant-wait window is
                    # tiny relative to per-started-minute billing.
                    meters["telephony_seconds"] = duration_sec
                    cost_payload = {
                        "project_id": project_id,
                        "tenant_id": admin_id,
                        "lead_id": metadata.get("lead_id"),
                        "room_name": getattr(getattr(ctx, "room", None), "name", "") or "",
                        "test_call": bool(metadata.get("test_call")),
                        "started_at": call_started_dt.isoformat(),
                        "ended_at": ended_dt.isoformat(),
                        "duration_seconds": duration_sec,
                        "meters": meters,
                        "models_used": models_used,
                    }
                    await asyncio.wait_for(post_call_cost(cost_payload), timeout=4.0)
                else:
                    logger.warning(
                        "[%s] cost POST skipped — project_id=%s admin_id=%s in metadata",
                        _ts(), project_id, admin_id,
                    )
            except asyncio.TimeoutError:
                logger.error("[%s] cost POST timed out", _ts())
            except Exception as e:
                logger.error("[%s] cost POST failed: %s", _ts(), e)

            # Mark done so the backstop add_shutdown_callback invocation
            # becomes a no-op. Do this in finally so a crash still prevents
            # double-execution.
            agent._shutdown_done.set()
            logger.info("[%s] >>>>> _on_shutdown EXITED <<<<<", _ts())
            _flush_logs()


    # Wire up the shutdown handler:
    #   - Store it on the agent so end_call / _hangup can invoke it eagerly
    #     before room.delete_room() fires.
    #   - ALSO register via add_shutdown_callback as a backstop for any
    #     shutdown path that doesn't go through end_call / _hangup (e.g.
    #     SIGTERM, crash). The idempotency guard inside _on_shutdown
    #     prevents double-execution.
    agent._shutdown_handler = _on_shutdown
    ctx.add_shutdown_callback(_on_shutdown)

    logger.info("[%s] Waiting for participant...", _ts())
    try:
        await ctx.wait_for_participant()
    except Exception as e:
        # Participant never joined (no answer / voicemail / SIP timeout).
        # Without this branch, the entrypoint would raise out before any
        # status update was POSTed, and the lead would stay `pending_call`
        # forever. Mark as not_reachable so the queue doesn't re-dial it
        # in a tight loop. dispatch.py also calls /call-started right after
        # SIP create as a backstop, but this is the per-call truth.
        logger.warning("[%s] wait_for_participant failed: %s — marking not_reachable", _ts(), e)
        lead_id = metadata.get("lead_id")
        if lead_id:
            try:
                await post_lead_outcome(lead_id, "not_reachable",
                                        reason=f"wait_for_participant: {type(e).__name__}")
            except Exception as e2:
                logger.error("post_lead_outcome from no-participant branch failed: %s", e2)
        return
    logger.info("[%s] Participant joined — starting session", _ts())

    # ── Early transcript save on participant disconnect ────────────────
    # When the user hangs up, the SIP participant leaves the room. This
    # fires BEFORE the shutdown callback and BEFORE the silence watchdog
    # detects inactivity. We eagerly save the transcript to disk here so
    # that even if the process is killed before _on_shutdown completes,
    # the conversation is already persisted locally.
    @ctx.room.on("participant_disconnected")
    def _on_participant_left(participant):
        logger.info(
            "[%s] Participant %s disconnected — eagerly saving transcript to disk",
            _ts(), getattr(participant, "identity", "unknown"),
        )
        lead_id = metadata.get("lead_id")
        early_transcript = _build_transcript_text()
        if early_transcript:
            _save_transcript_to_disk(lead_id, early_transcript)

    try:
        await session.start(agent=agent, room=ctx.room)
    except Exception as e:
        # session.start blew up before the conversation got going. Persist
        # whatever transcript we have (usually empty at this point) so the
        # error doesn't silently drop the call.
        logger.error("[%s] session.start failed: %s", _ts(), e)
        _persist_progressive()
        raise

    # Start the silence watchdog and hard-timeout watchdog. Both are
    # cancelled by _on_shutdown via state["call_ending"] + task.cancel().
    # Stored in state so the closure can read them lazily.
    state["silence_task"] = asyncio.create_task(
        _silence_watchdog(), name="silence-watchdog",
    )
    state["hard_timeout_task"] = asyncio.create_task(
        _hard_timeout_watchdog(), name="hard-timeout-watchdog",
    )
    logger.info(
        "[%s] Watchdogs armed: silence=%s/%s/%d nudges, hard_timeout=%.0fs",
        _ts(), SILENCE_FIRST_DELAY, SILENCE_FOLLOWUP_DELAY,
        MAX_SILENCE_PROMPTS, HARD_CALL_TIMEOUT,
    )


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name="sales-agent",
        )
    )