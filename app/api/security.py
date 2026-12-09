"""API-key authentication for user-scoped API access."""

import hmac
import os
import re
from dataclasses import dataclass

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

API_KEYS_ENV = "RAG_AGENT_API_KEYS"
USER_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass(frozen=True)
class Principal:
    user_id: str


def load_api_keys() -> dict[str, str]:
    """Parse ``user:key`` pairs from the environment into ``{user_id: key}``."""
    keys: dict[str, str] = {}
    for entry in (part.strip() for part in os.getenv(API_KEYS_ENV, "").split(",")):
        if not entry:
            continue
        user_id, separator, key = entry.partition(":")
        user_id, key = user_id.strip(), key.strip()
        if not separator or not key or not USER_ID_PATTERN.fullmatch(user_id):
            raise RuntimeError(
                f"{API_KEYS_ENV} entries must look like user_id:key, where user_id "
                "uses only letters, digits, '_' or '-'."
            )
        if user_id in keys:
            raise RuntimeError(f"{API_KEYS_ENV} lists user_id {user_id!r} twice.")
        if any(
            hmac.compare_digest(key.encode("utf-8"), existing.encode("utf-8"))
            for existing in keys.values()
        ):
            raise RuntimeError(f"{API_KEYS_ENV} assigns the same key to multiple users.")
        keys[user_id] = key
    return keys


def require_api_keys() -> dict[str, str]:
    """Fail fast at startup instead of silently serving an open API."""
    keys = load_api_keys()
    if not keys:
        raise RuntimeError(
            f"Set {API_KEYS_ENV} (user_id:key pairs) before starting the API."
        )
    return keys


def authenticated_user(
    api_key: str | None = Security(_api_key_header),
) -> Principal:
    try:
        keys = load_api_keys()
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is misconfigured.",
        ) from error
    if not keys:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured.",
        )
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    candidate = api_key.encode("utf-8")
    matched: str | None = None
    for user_id, key in keys.items():
        if hmac.compare_digest(candidate, key.encode("utf-8")):
            matched = user_id
    if matched is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return Principal(user_id=matched)
