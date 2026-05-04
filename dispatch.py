"""
dispatch.py — Outbound call dispatcher.

Two ways to use this module:

1. As a library (recommended) — imported by dispatch_service.py (FastAPI):

       from dispatch import dispatch_admin_queue
       count = await dispatch_admin_queue(admin_id)

   `dispatch_admin_queue` pulls all `pending_call` leads for that admin from
   the backend (/api/voice/leads/pending), then dispatches a LiveKit call
   for each. Returns the number of leads queued.

2. As a CLI (for offline testing):

       python dispatch.py --admin <ADMIN_MONGO_ID>
       python dispatch.py --csv leads.csv --admin <ADMIN_MONGO_ID>

The Mongo `_id` and admin `_id` are always passed into the agent's job
metadata so agent.py can POST a precisely-targeted /api/voice/qualify after
the call ends — that's what triggers round-robin assignment on the backend.
"""

import argparse
import asyncio
import csv
import json
import logging
import time

import aiohttp
from livekit.api import LiveKitAPI
from livekit.protocol.room import CreateRoomRequest
from livekit.protocol.agent_dispatch import CreateAgentDispatchRequest
from livekit.protocol.sip import CreateSIPParticipantRequest

from config import settings

logger = logging.getLogger("dispatch")
logging.basicConfig(level=getattr(logging, settings.log_level), format="%(asctime)s %(message)s")

INTER_CALL_DELAY = 30  # seconds between calls
MAX_CONCURRENT = 3


async def fetch_pending_leads(admin_id: str) -> list[dict]:
    """Pull `pending_call` leads for this admin from the backend.

    Returns a list of dicts shaped like:
        {"lead_id": "<mongo _id>", "lead_name": "...", "lead_phone": "+91...",
         "preferred_language": "ta-IN"}
    """
    if not settings.voice_agent_api_key:
        raise RuntimeError("VOICE_AGENT_API_KEY not set in .env")

    url = f"{settings.backend_url.rstrip('/')}/api/voice/leads/pending"
    headers = {"X-Voice-API-Key": settings.voice_agent_api_key}
    params = {"adminId": admin_id}

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
        async with session.get(url, headers=headers, params=params) as resp:
            if resp.status >= 400:
                body = await resp.text()
                raise RuntimeError(f"Backend returned {resp.status}: {body}")
            data = await resp.json()

    leads = []
    for l in data.get("leads", []):
        leads.append({
            "lead_id": l["id"],
            "lead_name": l.get("name") or "Sir",
            "lead_phone": l["phone"],
            "preferred_language": "ta-IN",
            "project_id": l.get("projectId"),
        })
    return leads


async def fetch_admin_config(admin_id: str, project_id: str | None = None) -> dict:
    """Pull the admin's company + voice config from the backend.

    Returns {} on any failure — the agent has sane defaults so the call
    can still proceed.
    """
    if not settings.voice_agent_api_key:
        return {}
    url = f"{settings.backend_url.rstrip('/')}/api/voice/admin-config"
    headers = {"X-Voice-API-Key": settings.voice_agent_api_key}
    params = {"adminId": admin_id}
    if project_id:
        params["projectId"] = project_id
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async with s.get(url, headers=headers, params=params) as resp:
                if resp.status >= 400:
                    logger.warning("admin-config GET %s: %s", resp.status, await resp.text())
                    return {}
                return await resp.json()
    except Exception as e:
        logger.warning("admin-config GET failed: %s", e)
        return {}


async def post_call_started(lead_id: str) -> None:
    """Mark the lead as `calling` immediately after SIP create succeeds.

    This is the safety net for the "stuck pending_call" bug: if the agent
    process never gets to its shutdown callback (worker busy, timeout,
    crash), the lead must NOT remain in `pending_call` state — otherwise
    the next dispatch sweep re-dials the same number forever.
    """
    if not settings.voice_agent_api_key or not lead_id:
        return
    url = f"{settings.backend_url.rstrip('/')}/api/voice/call-started"
    headers = {
        "Content-Type": "application/json",
        "X-Voice-API-Key": settings.voice_agent_api_key,
    }
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async with s.post(url, json={"leadId": lead_id}, headers=headers) as resp:
                if resp.status >= 400:
                    logger.error("call-started POST failed %s: %s", resp.status, await resp.text())
    except Exception as e:
        logger.error("call-started POST exception: %s", e)


async def post_lead_outcome(lead_id: str, outcome: str, reason: str | None = None) -> None:
    """Mark a lead with a non-scoring outcome (wrong_number, failed, etc.).

    Mirrors agent.post_lead_outcome — duplicated here so dispatch.py has no
    runtime dependency on agent.py. We use the existing voice-agent shared
    secret + backend URL from settings. Retries up to 3 times with backoff.
    """
    if not settings.voice_agent_api_key or not lead_id:
        return
    url = f"{settings.backend_url.rstrip('/')}/api/voice/lead-outcome"
    headers = {
        "Content-Type": "application/json",
        "X-Voice-API-Key": settings.voice_agent_api_key,
    }
    payload = {"leadId": lead_id, "outcome": outcome}
    if reason:
        payload["reason"] = reason

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=15)
            ) as session:
                async with session.post(url, json=payload, headers=headers) as resp:
                    body = await resp.text()
                    if resp.status >= 500:
                        logger.warning(
                            "outcome POST attempt %d/%d got %s: %s",
                            attempt, max_retries, resp.status, body,
                        )
                    elif resp.status >= 400:
                        logger.error("outcome POST failed %s: %s", resp.status, body)
                        return
                    else:
                        logger.info("outcome POST ok (%s): %s", outcome, body)
                        return
        except Exception as e:
            logger.warning("outcome POST attempt %d/%d exception: %s", attempt, max_retries, e)

        if attempt < max_retries:
            await asyncio.sleep(1.0 * (2 ** (attempt - 1)))

    logger.error("outcome POST (%s) failed after %d attempts", outcome, max_retries)


def load_csv_leads(csv_path: str) -> list[dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


async def dispatch_single(
    lk: LiveKitAPI,
    lead: dict,
    admin_id: str,
    sem: asyncio.Semaphore,
    admin_config: dict | None = None,
) -> None:
    lead_id = lead["lead_id"]
    lead_name = lead.get("lead_name") or "Sir"
    lead_phone = lead["lead_phone"]
    preferred = lead.get("preferred_language", "ta-IN")
    masked = f"****{lead_phone[-4:]}" if len(lead_phone) >= 4 else "****"

    async with sem:
        # Room name needs to be safe for LiveKit (no slashes etc). lead_id may
        # be a Mongo _id (24 hex chars), which is fine.
        room = f"lead-{lead_id}-{int(time.time())}"

        try:
            await lk.room.create_room(CreateRoomRequest(name=room))
        except Exception:
            logger.exception("[%s] Failed to create room", lead_id)
            return

        # IMPORTANT: lead_id and admin_id are read by agent.py in the shutdown
        # hook to POST /api/voice/qualify. Without these, the backend can't
        # locate the lead and won't run round-robin assignment.
        # admin_config carries the company name, default locations, voice
        # selection, greeting, etc., as edited from the Settings tabs. The
        # agent reads it in entrypoint() and uses it to override the static
        # agent_config.json on disk.
        metadata = json.dumps({
            "lead_id": lead_id,
            "admin_id": admin_id,
            # project_id is used by agent.py's cost POST to scope the bill
            # row. Without it, /api/voice/call-cost rejects the row.
            "project_id": lead.get("project_id"),
            "lead_name": lead_name,
            "lead_phone": lead_phone,
            "preferred_language": (
                (admin_config or {}).get("voice", {}).get("language") or preferred
            ),
            "admin_config": admin_config or {},
        })

        try:
            await lk.agent_dispatch.create_dispatch(
                CreateAgentDispatchRequest(agent_name="sales-agent", room=room, metadata=metadata)
            )
        except Exception:
            logger.exception("[%s] Failed to dispatch agent", lead_id)
            return

        try:
            await lk.sip.create_sip_participant(
                CreateSIPParticipantRequest(
                    sip_trunk_id=settings.livekit_sip_trunk_id,
                    sip_call_to=lead_phone,
                    room_name=room,
                    participant_identity=f"phone-{lead_id}",
                    participant_name=lead_name,
                )
            )
            logger.info("[%s] Call triggered to %s in room %s", lead_id, masked, room)
            # Move the lead out of `pending_call` immediately. Without this,
            # if the agent worker is busy / hangs / crashes before its
            # shutdown callback runs, the lead would stay `pending_call`
            # forever (this is the Farook bug from 2026-04-07).
            await post_call_started(lead_id)
        except Exception as e:
            # SIP create failure usually means: invalid number, refused by
            # carrier, or trunk problem. Without this, the lead would stay in
            # `pending_call` forever and get re-dialed every campaign — wasting
            # SIP attempts on numbers that are never going to connect. Mark it
            # as `wrong_number` so it drops out of the pending queue.
            #
            # We log + mark, but do NOT re-raise: the dispatch loop should
            # continue to the next lead even when one fails.
            logger.exception("[%s] Failed to call %s — marking wrong_number", lead_id, masked)
            await post_lead_outcome(
                lead_id,
                "wrong_number",
                reason=f"SIP create failed: {type(e).__name__}: {e}"[:200],
            )


async def dispatch_leads(leads: list[dict], admin_id: str) -> None:
    if not leads:
        logger.warning("No leads to dispatch")
        return

    sem = asyncio.Semaphore(MAX_CONCURRENT)
    lk = LiveKitAPI(
        url=settings.livekit_url,
        api_key=settings.livekit_api_key,
        api_secret=settings.livekit_api_secret,
    )

    logger.info("Dispatching %d leads for admin=%s", len(leads), admin_id)

    config_cache: dict[str | None, dict] = {}

    async def get_cfg(pid: str | None) -> dict:
        if pid in config_cache:
            return config_cache[pid]
        cfg = await fetch_admin_config(admin_id, pid)
        if cfg:
            pf = cfg.get("projectFacts") or {}
            # Prefer projectFacts.company_name (the authoritative source
            # the admin fills in the Project Facts form) over the legacy
            # CompanyProfile.company_name which may be empty for projects
            # that only use the new Project Facts flow.
            display_company = (
                pf.get("company_name")
                or cfg.get("company", {}).get("name")
                or "MISSING"
            )
            logger.info(
                "Loaded admin config (project=%s): company=%s voice=%s knowledge_chars=%d "
                "project_facts=%s pricing_rows=%d facts_complete=%s",
                pid,
                display_company,
                cfg.get("voice", {}).get("speaker"),
                len(cfg.get("knowledge") or ""),
                pf.get("project_name") or "MISSING",
                len(pf.get("pricing") or []),
                cfg.get("projectFactsComplete"),
            )
        config_cache[pid] = cfg
        return cfg

    for i, lead in enumerate(leads):
        admin_config = await get_cfg(lead.get("project_id"))
        await dispatch_single(lk, lead, admin_id, sem, admin_config=admin_config)
        if i < len(leads) - 1:
            logger.info("Waiting %ds...", INTER_CALL_DELAY)
            await asyncio.sleep(INTER_CALL_DELAY)

    await lk.aclose()
    logger.info("All %d leads dispatched", len(leads))


# ── High-level API for the FastAPI sidecar ────────────────────────────────────
async def dispatch_admin_queue(admin_id: str) -> int:
    """Fetch all pending_call leads for `admin_id` from the backend and
    dispatch a LiveKit call for each.

    Returns the number of leads that were queued (not the number that
    eventually answered). Designed to be called from a FastAPI background
    task so the HTTP response can return immediately.
    """
    leads = await fetch_pending_leads(admin_id)
    if not leads:
        logger.info("No pending leads for admin=%s", admin_id)
        return 0

    await dispatch_leads(leads, admin_id)
    return len(leads)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispatch outbound voice calls")
    parser.add_argument(
        "--admin",
        required=True,
        help="Admin Mongo _id (tenant). Required so qualify POST can scope round-robin.",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional CSV path. If omitted, pulls pending leads from the backend.",
    )
    args = parser.parse_args()

    if args.csv:
        leads = load_csv_leads(args.csv)
        logger.info("Loaded %d leads from %s", len(leads), args.csv)
    else:
        leads = asyncio.run(fetch_pending_leads(args.admin))
        logger.info("Fetched %d pending leads from backend", len(leads))

    asyncio.run(dispatch_leads(leads, args.admin))


if __name__ == "__main__":
    main()
