"""Control-plane `/admin/*` endpoints protected by separate `X-Admin-Key` authentication."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import IntegrityError

from sentinel.guard.tool_approval import mint_approval_token
from sentinel.schemas import (
    CachePurgeRequest,
    CreateExperimentRequest,
    CreateKeyRequest,
    CreateKeyResponse,
    CreateTenantRequest,
    ExperimentResponse,
    ExperimentVariant,
    KeyMetadataResponse,
    TenantPolicy,
    TenantResponse,
    UpsertPriceRequest,
)

if TYPE_CHECKING:
    from sentinel.api.app import GatewayRuntime

router = APIRouter(prefix="/admin", tags=["admin"])


def _get_runtime(request: Request) -> GatewayRuntime:
    return request.app.state.runtime  # type: ignore[no-any-return]


def require_admin(
    request: Request,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
) -> GatewayRuntime:
    """Enforce separate admin authentication (Section 17: admin API exposure mitigation)."""
    rt = _get_runtime(request)
    if not rt.auth.verify_admin_key(x_admin_key, rt.settings.admin_api_key):
        raise HTTPException(
            status_code=401,
            detail={"error": {"message": "Invalid or missing X-Admin-Key", "type": "admin_auth_error"}},
        )
    return rt


@router.post("/tenants", response_model=TenantResponse, status_code=201)
async def create_tenant(
    body: CreateTenantRequest,
    rt: GatewayRuntime = Depends(require_admin),
) -> TenantResponse:
    try:
        row = rt.store.create_tenant(
            name=body.name,
            policy=body.policy,
            monthly_budget_usd=body.monthly_budget_usd,
        )
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail=f"Tenant {body.name!r} already exists") from exc
    return TenantResponse(
        id=row.id,
        name=row.name,
        policy=TenantPolicy.model_validate(row.policy),
        monthly_budget_usd=float(row.monthly_budget_usd),
        created_at=row.created_at,
    )


@router.get("/tenants", response_model=list[TenantResponse])
async def list_tenants(rt: GatewayRuntime = Depends(require_admin)) -> list[TenantResponse]:
    rows = rt.store.list_tenants()
    return [
        TenantResponse(
            id=r.id,
            name=r.name,
            policy=TenantPolicy.model_validate(r.policy),
            monthly_budget_usd=float(r.monthly_budget_usd),
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.put("/policies/{tenant_id}", response_model=TenantResponse)
async def update_policy(
    tenant_id: str,
    policy: TenantPolicy,
    rt: GatewayRuntime = Depends(require_admin),
) -> TenantResponse:
    row = rt.store.update_tenant_policy(tenant_id, policy)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Tenant {tenant_id!r} not found")
    rt.auth.invalidate_tenant(tenant_id)
    return TenantResponse(
        id=row.id,
        name=row.name,
        policy=TenantPolicy.model_validate(row.policy),
        monthly_budget_usd=float(row.monthly_budget_usd),
        created_at=row.created_at,
    )


@router.post("/keys", response_model=CreateKeyResponse, status_code=201)
async def create_key(
    body: CreateKeyRequest,
    rt: GatewayRuntime = Depends(require_admin),
) -> CreateKeyResponse:
    tenant = rt.store.get_tenant(body.tenant_id)
    if tenant is None:
        raise HTTPException(status_code=404, detail=f"Tenant {body.tenant_id!r} not found")
    row, raw_key = rt.auth.create_key(tenant.id)
    return CreateKeyResponse(
        id=row.id,
        tenant_id=row.tenant_id,
        key_prefix=row.key_prefix,
        api_key=raw_key,
        created_at=row.created_at,
    )


@router.get("/keys", response_model=list[KeyMetadataResponse])
async def list_keys(
    tenant_id: str | None = None,
    rt: GatewayRuntime = Depends(require_admin),
) -> list[KeyMetadataResponse]:
    rows = rt.store.list_api_keys(tenant_id=tenant_id)
    return [
        KeyMetadataResponse(
            id=r.id,
            tenant_id=r.tenant_id,
            key_prefix=r.key_prefix,
            revoked_at=r.revoked_at,
            last_used_at=r.last_used_at,
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.delete("/keys/{key_id}", response_model=KeyMetadataResponse)
async def revoke_key(
    key_id: str,
    rt: GatewayRuntime = Depends(require_admin),
) -> KeyMetadataResponse:
    row = rt.auth.revoke_key(key_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"API key {key_id!r} not found")
    return KeyMetadataResponse(
        id=row.id,
        tenant_id=row.tenant_id,
        key_prefix=row.key_prefix,
        revoked_at=row.revoked_at,
        last_used_at=row.last_used_at,
        created_at=row.created_at,
    )


@router.post("/experiments", response_model=ExperimentResponse, status_code=201)
async def create_experiment(
    body: CreateExperimentRequest,
    rt: GatewayRuntime = Depends(require_admin),
) -> ExperimentResponse:
    if rt.store.get_tenant(body.tenant_id) is None:
        raise HTTPException(status_code=404, detail=f"Tenant {body.tenant_id!r} not found")
    row = rt.store.create_experiment(
        name=body.name,
        tenant_id=body.tenant_id,
        alias=body.alias,
        variants=body.variants,
        status=body.status,
    )
    return ExperimentResponse(
        id=row.id,
        name=row.name,
        tenant_id=row.tenant_id,
        alias=row.alias,
        variants=[ExperimentVariant.model_validate(v) for v in row.variants],
        status=row.status,
        started_at=row.started_at,
        ended_at=row.ended_at,
    )


@router.get("/experiments", response_model=list[ExperimentResponse])
async def list_experiments(
    tenant_id: str | None = None,
    rt: GatewayRuntime = Depends(require_admin),
) -> list[ExperimentResponse]:
    rows = rt.store.list_experiments(tenant_id=tenant_id)
    return [
        ExperimentResponse(
            id=r.id,
            name=r.name,
            tenant_id=r.tenant_id,
            alias=r.alias,
            variants=[ExperimentVariant.model_validate(v) for v in r.variants],
            status=r.status,
            started_at=r.started_at,
            ended_at=r.ended_at,
        )
        for r in rows
    ]


@router.put("/experiments/{experiment_id}/status", response_model=ExperimentResponse)
async def set_experiment_status(
    experiment_id: str,
    status: str,
    rt: GatewayRuntime = Depends(require_admin),
) -> ExperimentResponse:
    if status not in {"active", "paused", "ended"}:
        raise HTTPException(status_code=400, detail="status must be active, paused, or ended")
    row = rt.store.set_experiment_status(experiment_id, status)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id!r} not found")
    return ExperimentResponse(
        id=row.id,
        name=row.name,
        tenant_id=row.tenant_id,
        alias=row.alias,
        variants=[ExperimentVariant.model_validate(v) for v in row.variants],
        status=row.status,
        started_at=row.started_at,
        ended_at=row.ended_at,
    )


@router.post("/cache/purge")
async def purge_cache(
    body: CachePurgeRequest | None = None,
    rt: GatewayRuntime = Depends(require_admin),
) -> dict[str, Any]:
    req = body or CachePurgeRequest()
    counts = await rt.cache.purge(
        tenant_id=req.tenant_id,
        alias=req.alias,
        entry_id=req.entry_id,
    )
    return {"status": "purged", **counts}


@router.post("/prices", status_code=201)
async def upsert_price(
    body: UpsertPriceRequest,
    rt: GatewayRuntime = Depends(require_admin),
) -> dict[str, Any]:
    rt.price_book.upsert(
        provider=body.provider,
        model=body.model,
        input_per_mtok=body.input_per_mtok,
        output_per_mtok=body.output_per_mtok,
        effective_from=body.effective_from,
    )
    return {"status": "saved", **body.model_dump(mode="json")}


@router.get("/prices")
async def list_prices(rt: GatewayRuntime = Depends(require_admin)) -> list[dict[str, Any]]:
    return [
        {
            "provider": r.provider,
            "model": r.model,
            "input_per_mtok": float(r.input_per_mtok),
            "output_per_mtok": float(r.output_per_mtok),
            "effective_from": r.effective_from.isoformat(),
        }
        for r in rt.store.list_prices()
    ]


@router.post("/drain")
async def toggle_drain(
    draining: bool = True,
    rt: GatewayRuntime = Depends(require_admin),
) -> dict[str, Any]:
    """K8s preStop hook target: fails /readyz so Ingress stops routing new connections."""
    rt.draining = draining
    return {"draining": rt.draining, "inflight": rt.inflight_count}


@router.post("/events/flush")
async def flush_events(rt: GatewayRuntime = Depends(require_admin)) -> dict[str, int]:
    drained = await rt.events.flush_now()
    return {"flushed": drained, "flushed_total": rt.events.flushed_total}


class ApproveToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    tool_name: str
    arguments: str = "{}"
    ttl_seconds: int = Field(default=300, ge=5, le=3600)


@router.post("/tools/approve")
async def approve_destructive_tool(
    body: ApproveToolRequest,
    rt: GatewayRuntime = Depends(require_admin),
) -> dict[str, Any]:
    """Mint a short-TTL HMAC-SHA-256 `X-Tool-Approval` token for a destructive tool call (L5b)."""
    if rt.store.get_tenant(body.tenant_id) is None:
        raise HTTPException(status_code=404, detail={"error": {"message": "Tenant not found"}})
    token, expires_at, args_hash = mint_approval_token(
        pepper=rt.settings.key_hash_pepper,
        tenant_id=body.tenant_id,
        tool_name=body.tool_name,
        arguments=body.arguments,
        ttl_seconds=body.ttl_seconds,
    )
    return {
        "header": "X-Tool-Approval",
        "token": token,
        "tenant_id": body.tenant_id,
        "tool_name": body.tool_name,
        "args_hash": args_hash,
        "expires_at": expires_at,
    }
