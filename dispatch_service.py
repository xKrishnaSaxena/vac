"""
dispatch_service.py — FastAPI sidecar for triggering call campaigns.

The Express backend (RealEstate-Auth-backend) doesn't speak LiveKit directly.
When a Customer Admin clicks "Start Queue" in the frontend, the request hits
Express (which authenticates them via JWT), and Express then proxies to this
sidecar with the admin's Mongo `_id` from the JWT payload. This sidecar uses
the existing dispatch.py logic to fetch pending leads from the backend and
fire LiveKit jobs.

Auth: shared secret in `X-Dispatch-Key` header (env DISPATCH_SERVICE_KEY).
This is a private localhost service — never expose it to the internet.

Endpoints:
    POST /dispatch/start         body: {"adminId": "<mongo _id>"}
    GET  /health

Run:
    uvicorn dispatch_service:app --host 127.0.0.1 --port 5001 --reload
"""

import logging

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from pydantic import BaseModel

from config import settings
from dispatch import dispatch_admin_queue, fetch_pending_leads

logger = logging.getLogger("dispatch-service")
logging.basicConfig(level=getattr(logging, settings.log_level), format="%(asctime)s %(message)s")

DISPATCH_SERVICE_KEY = settings.dispatch_service_key

app = FastAPI(title="MyConversion Dispatch Sidecar", version="0.1.0")


class StartRequest(BaseModel):
    adminId: str


def _check_key(provided: str | None) -> None:
    if not DISPATCH_SERVICE_KEY:
        raise HTTPException(
            status_code=500,
            detail="DISPATCH_SERVICE_KEY not configured on dispatch service",
        )
    if provided != DISPATCH_SERVICE_KEY:
        raise HTTPException(status_code=401, detail="Invalid dispatch key")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "dispatch-service"}


@app.post("/dispatch/start", status_code=202)
async def start_dispatch(
    body: StartRequest,
    background: BackgroundTasks,
    x_dispatch_key: str | None = Header(default=None, alias="X-Dispatch-Key"),
) -> dict:
    """Kick off the call queue for the given admin.

    We do a synchronous lookup of the lead count so the HTTP response
    can tell the frontend exactly how many leads were queued, then run
    the actual LiveKit dispatch in a background task so the request
    returns immediately.
    """
    _check_key(x_dispatch_key)

    admin_id = body.adminId.strip()
    if not admin_id:
        raise HTTPException(status_code=400, detail="adminId is required")

    # Pre-fetch so we can return an accurate count in the response.
    try:
        leads = await fetch_pending_leads(admin_id)
    except Exception as e:
        logger.exception("fetch_pending_leads failed")
        raise HTTPException(status_code=502, detail=f"Failed to fetch leads: {e}")

    if not leads:
        return {"queued": 0, "message": "No pending leads to call"}

    async def _runner() -> None:
        try:
            count = await dispatch_admin_queue(admin_id)
            logger.info("Background dispatch finished, queued=%d", count)
        except Exception:
            logger.exception("Background dispatch failed")

    background.add_task(_runner)

    return {
        "queued": len(leads),
        "message": f"Queued {len(leads)} leads for outbound dialing",
    }
