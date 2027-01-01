"""FastAPI routes for the Agentic AI Research Assistant."""
from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from src.agent.orchestrator import load_audit_log, run_agent_query
from src.agent.tools import AGENT_CATALOG

agent_router = APIRouter(prefix="/api/agent", tags=["agentic-ai"])


class AgentQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    confirm: bool = Field(False)
    authorization_token: str | None = Field(None)


@agent_router.get("/info")
def get_agent_info():
    return {
        "agents": AGENT_CATALOG,
        "audit_log": load_audit_log(limit=20),
    }


@agent_router.post("/query")
def post_agent_query(request: Request, body: AgentQueryRequest):
    return run_agent_query(
        body.query,
        request.app.state.assets,
        confirm=body.confirm,
        authorization_token=body.authorization_token,
    )


@agent_router.get("/audit-log")
def get_agent_audit_log():
    return {"audit_log": load_audit_log(limit=50)}
