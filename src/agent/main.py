from __future__ import annotations

import asyncio
import sys
import webbrowser
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from agent.api import router, supervisor, websocket_endpoint
from agent.auth import check_request, has_active_session, host_allowed, issue_login_code, login_url
from agent.auth_api import router as auth_router
from agent.autonomy_api import router as autonomy_router
from agent.config import get_settings
from agent.database import init_database, session_factory
from agent.events import broker
from agent.frontend import frontend_response
from agent.mcp_api import router as mcp_router
from agent.message_tree_api import router as message_tree_router
from agent.settings_api import router as settings_router
from agent.skills_api import router as skills_router
from agent.speech_api import router as speech_router
from agent.speech_api import settings_router as speech_settings_router
from agent.team_api import router as team_router
from agent.team_runtime import recover_teams, shutdown_teams

settings = get_settings()
PROTECTED_PREFIXES = ("/api", "/docs", "/openapi.json", "/redoc")
PUBLIC_PATHS = frozenset({"/api/health"})


async def announce_login_link() -> None:
    """Print a one-time login link when nobody is logged in yet (Jupyter-style)."""
    async with session_factory() as db:
        if await has_active_session(db):
            return
        url = login_url(settings, await issue_login_code(db, settings))
    minutes = settings.auth_link_ttl_seconds // 60
    print(
        f"\n  Python Agent: ссылка для входа (одноразовая, {minutes} мин):\n  {url}\n",
        flush=True,
    )
    if settings.auth_open_browser and settings.binds_loopback and sys.stdout.isatty():
        webbrowser.open(url)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings.validate_runtime_security()
    await init_database()
    if settings.execution_mode == "embedded":
        await recover_teams()
    await broker.start(settings, listen=True)
    await announce_login_link()
    reconciler = (
        supervisor.start_reconciliation() if settings.execution_mode == "embedded" else None
    )
    try:
        yield
    finally:
        if reconciler is not None:
            reconciler.cancel()
            await asyncio.gather(reconciler, return_exceptions=True)
        await shutdown_teams()
        await supervisor.shutdown()
        await broker.stop()


app = FastAPI(title="Python Agent", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def browser_auth(request: Request, call_next: RequestResponseEndpoint) -> Response:
    # Exact Host matching defeats DNS rebinding against the local API.
    if not host_allowed(settings, request.headers.get("host")):
        return JSONResponse({"detail": "Invalid host"}, status_code=400)
    path = request.url.path
    if path in PUBLIC_PATHS or not path.startswith(PROTECTED_PREFIXES):
        return await call_next(request)
    async with session_factory() as db:
        check = await check_request(
            db, settings, request.headers, request.cookies, request.method, require_origin=False
        )
    if not check.ok:
        return JSONResponse({"detail": check.detail}, status_code=check.status)
    request.state.auth_id = check.auth.id_hash if check.auth else None
    request.state.actor_user_id = check.auth.user_id if check.auth is not None else None
    return await call_next(request)


app.include_router(auth_router)
app.include_router(team_router)
app.include_router(autonomy_router)
app.include_router(settings_router)
app.include_router(speech_settings_router)
app.include_router(skills_router)
app.include_router(mcp_router)
app.include_router(speech_router)
app.include_router(router)
app.include_router(message_tree_router)
app.add_api_websocket_route("/ws", websocket_endpoint)


if settings.frontend_dist.is_dir():
    assets = settings.frontend_dist / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{path:path}", include_in_schema=False, response_model=None)
    async def frontend(path: str) -> FileResponse | JSONResponse:
        return frontend_response(settings.frontend_dist, path)
else:

    @app.get("/", include_in_schema=False)
    async def root() -> JSONResponse:
        return JSONResponse(
            {
                "service": "python-agent",
                "status": "ok",
                "docs": "/docs",
                "frontend": "run npm install && npm run build in frontend/",
            }
        )


def run() -> None:
    uvicorn.run(
        "agent.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        proxy_headers=bool(settings.trusted_proxy_ips),
        forwarded_allow_ips=settings.trusted_proxy_ips or None,
    )


if __name__ == "__main__":
    run()
