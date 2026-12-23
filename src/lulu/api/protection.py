"""Request protection: the checks that run before any model call."""

import logging
from collections.abc import Awaitable, Callable
from ipaddress import ip_address

import httpx2
from fastapi import HTTPException, Request

from ..settings import Secrets, Settings
from .rate_limit import RateLimiter
from .turnstile import TurnstileUnavailable, is_human

logger = logging.getLogger(__name__)

TURNSTILE_HEADER = "X-Turnstile-Token"


def _client_ip(request: Request, header: str | None) -> str:
    peer = request.client.host if request.client else "unknown"
    if header is None:
        return peer
    values = ",".join(request.headers.getlist(header))  # a repeated header is not one IP either
    try:
        if "%" in values:  # an IPv6 zone may hold any text, even a comma and a second IP
            raise ValueError("IPv6 zone")
        return str(ip_address(values.strip()))
    except ValueError:
        # Falling back is safe but strict: everyone behind the proxy shares one limit.
        logger.warning("%s does not hold one IP address, check client_ip_header", header)
        return peer


async def _check_turnstile(
    token: str, secret_key: str, transport: httpx2.AsyncBaseTransport | None
) -> None:
    try:
        passed = await is_human(token, secret_key, transport)
    except TurnstileUnavailable:
        logger.exception("turnstile verification failed")
        raise HTTPException(503, "turnstile check unavailable") from None
    if not passed:
        raise HTTPException(403, "turnstile check failed")


def build_protection(
    settings: Settings,
    secrets: Secrets,
    clock: Callable[[], float],
    turnstile_transport: httpx2.AsyncBaseTransport | None,
) -> Callable[[Request], Awaitable[bool]]:
    """A FastAPI dependency that rejects a bad request, and says if it is rate limited."""
    limiter = RateLimiter(settings.limits.messages_per_minute, clock)

    async def protect(request: Request) -> bool:
        if settings.allowed_origins:
            if request.headers.get("origin") not in settings.allowed_origins:
                raise HTTPException(403, "origin not allowed")
        if not limiter.allow(_client_ip(request, settings.client_ip_header)):
            return True
        if secrets.turnstile_secret_key:
            token = request.headers.get(TURNSTILE_HEADER, "")
            await _check_turnstile(token, secrets.turnstile_secret_key, turnstile_transport)
        return False

    return protect
