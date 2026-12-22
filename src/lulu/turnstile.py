"""Server-side Cloudflare Turnstile verification."""

import logging

import httpx2

logger = logging.getLogger(__name__)

SITEVERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
MAX_TOKEN_CHARS = 2048
TIMEOUT_SECONDS = 10


class TurnstileUnavailable(Exception):
    """Cloudflare gave no usable verdict."""


async def is_human(
    token: str, secret_key: str, transport: httpx2.AsyncBaseTransport | None = None
) -> bool:
    if not token or len(token) > MAX_TOKEN_CHARS:
        return False
    try:
        async with httpx2.AsyncClient(transport=transport, timeout=TIMEOUT_SECONDS) as client:
            response = await client.post(
                SITEVERIFY_URL, data={"secret": secret_key, "response": token}
            )
        result = response.raise_for_status().json()
    except (httpx2.HTTPError, ValueError) as error:
        raise TurnstileUnavailable(str(error)) from error
    if not isinstance(result, dict):
        raise TurnstileUnavailable("the verdict is not a JSON object")
    if result.get("success") is True:
        return True
    logger.warning("turnstile rejected a token: %s", result.get("error-codes"))
    return False
