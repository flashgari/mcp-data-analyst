"""FastAPI backend: POST /api/ask wraps the Claude<->MCP agent, GET
/api/tools introspects the live MCP tool schema, and / serves the
static dashboard. The MCP server + client are started once at app
startup (FastAPI lifespan) and reused across requests rather than
reconnecting per call.

Without ANTHROPIC_API_KEY set, /api/ask runs in demo mode: the exact
same agent loop and MCP tools, but with a small rule-based stand-in for
the LLM (see agent/demo_llm.py) instead of a real Claude call. Every
demo response is labeled ``"mode": "demo"`` in the JSON and prefixed
"[demo mode]" in its text -- never silently presented as a real answer.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from mcp import Client
from pydantic import BaseModel

from agent.claude_agent import AgentError, ChartSpec, ClaudeDataAnalystAgent
from agent.demo_llm import make_demo_create_message
from mcp_server.server import build_server

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str


def create_app(create_message: Callable[..., Any] | None = None) -> FastAPI:
    """``create_message``: inject a fake LLM callable for tests. When left
    as None, the app uses the real Claude API if ANTHROPIC_API_KEY is set,
    or falls back to demo mode (a fresh scripted callable per request)
    otherwise -- the same behavior the deployed app has.
    """
    forced_create_message = create_message

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        server = build_server()
        async with Client(server) as mcp_client:
            app.state.mcp_client = mcp_client
            yield

    app = FastAPI(title="MCP Data Analyst", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict:
        return {"ok": True}

    @app.get("/api/tools")
    async def list_tools() -> dict:
        result = await app.state.mcp_client.list_tools()
        return {"tools": [{"name": t.name, "description": t.description} for t in result.tools]}

    @app.post("/api/ask")
    async def ask(payload: AskRequest) -> dict:
        if forced_create_message is not None:
            create_message, mode = forced_create_message, "test"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            create_message, mode = None, "live"  # agent constructs the real anthropic client itself
        else:
            create_message, mode = make_demo_create_message(), "demo"

        agent = ClaudeDataAnalystAgent(app.state.mcp_client, create_message=create_message)
        try:
            answer = await agent.ask(payload.question)
        except AgentError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return {
            "answer": answer.text,
            "chart": _chart_to_json(answer.chart),
            "tool_calls": [
                {"name": c.name, "arguments": c.arguments, "is_error": c.is_error} for c in answer.tool_calls
            ],
            "mode": mode,
        }

    return app


def _chart_to_json(chart: ChartSpec | None) -> dict | None:
    if chart is None:
        return None
    return {"type": chart.type, "title": chart.title, "labels": chart.labels, "values": chart.values}


app = create_app()
