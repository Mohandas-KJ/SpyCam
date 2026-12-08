"""
SpyCam - Streaming Security

Provides authentication for both API clients (Bearer token via
SPYCAM_ACCESS_TOKEN) and the web interface (password verified
against the Linux credential store with HttpOnly session cookies).
"""

import logging
import os
import secrets
from threading import Lock
from time import monotonic

from fastapi import HTTPException, Request, status
from fastapi.security import HTTPBearer

from spycam.streaming.credentials import WebCredentialStore
from spycam.utils.logger import get_logger


TOKEN_ENVIRONMENT_VARIABLE = "SPYCAM_ACCESS_TOKEN"
MINIMUM_TOKEN_LENGTH = 32
SESSION_COOKIE_NAME = "spycam_session"
SESSION_TTL_SECONDS = 12 * 3600


class StreamingSecurity:
    """Authenticates requests to SpyCam streaming and web UI endpoints."""

    def __init__(
        self,
        token: str | None = None,
        credential_store: WebCredentialStore | None = None,
        session_ttl_seconds: float = SESSION_TTL_SECONDS,
        logger: logging.Logger | None = None,
    ) -> None:
        self.logger = logger or get_logger("streaming.security")
        self._bearer_scheme = HTTPBearer(auto_error=False)
        self.credential_store = credential_store or WebCredentialStore()
        self.session_ttl_seconds = float(session_ttl_seconds)
        self._sessions: dict[str, float] = {}
        self._session_lock = Lock()

        raw_token = (
            token
            if token is not None
            else os.environ.get(TOKEN_ENVIRONMENT_VARIABLE)
        )
        self._access_token = raw_token.strip() if raw_token else None

        if self._access_token is not None:
            if len(self._access_token) < MINIMUM_TOKEN_LENGTH:
                raise ValueError(
                    f"{TOKEN_ENVIRONMENT_VARIABLE} must contain "
                    f"at least {MINIMUM_TOKEN_LENGTH} characters."
                )

        if self.is_configured:
            self.logger.info("Streaming authentication configured.")
        else:
            self.logger.warning(
                "Streaming authentication is not configured. "
                "Run 'sudo spycam web config' or set %s. "
                "Protected requests will be rejected.",
                TOKEN_ENVIRONMENT_VARIABLE,
            )

    @property
    def is_configured(self) -> bool:
        """Return True if either a web password or bearer token is configured."""
        return self._access_token is not None or self.credential_store.is_configured

    def verify_token(self, token: str) -> bool:
        """
        Verify a candidate secret against SPYCAM_ACCESS_TOKEN or the stored
        system web password using constant-time comparison.
        """
        if not token:
            return False

        if self._access_token and secrets.compare_digest(self._access_token, token):
            return True

        return self.credential_store.verify_password(token)

    def create_session(self) -> str:
        """Issue a new random web session identifier."""
        session_id = secrets.token_urlsafe(32)
        expires_at = monotonic() + self.session_ttl_seconds
        with self._session_lock:
            self._purge_expired_locked()
            self._sessions[session_id] = expires_at
        return session_id

    def verify_session(self, session_id: str | None) -> bool:
        """Check whether a web session cookie is valid and unexpired."""
        if not session_id:
            return False
        now = monotonic()
        with self._session_lock:
            self._purge_expired_locked(now)
            for existing_id, expires_at in self._sessions.items():
                if secrets.compare_digest(existing_id, session_id):
                    return expires_at > now
            return False

    def revoke_session(self, session_id: str | None) -> None:
        """Invalidate an active web session."""
        if not session_id:
            return
        with self._session_lock:
            for existing_id in list(self._sessions.keys()):
                if secrets.compare_digest(existing_id, session_id):
                    self._sessions.pop(existing_id, None)

    def _purge_expired_locked(self, now: float | None = None) -> None:
        current = now if now is not None else monotonic()
        expired = [sid for sid, exp in self._sessions.items() if exp <= current]
        for sid in expired:
            self._sessions.pop(sid, None)

    def is_request_authenticated(self, request: Request) -> bool:
        """Check whether an incoming request carries valid session cookie auth."""
        if not self.is_configured:
            return False
        cookie_id = request.cookies.get(SESSION_COOKIE_NAME)
        return self.verify_session(cookie_id)

    async def require_auth(self, request: Request) -> str:
        """
        FastAPI dependency requiring either a valid Bearer secret or an
        authenticated web session cookie.
        """
        if not self.is_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Streaming authentication is not configured.",
            )

        credentials = await self._bearer_scheme(request)
        if (
            credentials is not None
            and credentials.scheme.lower() == "bearer"
            and self.verify_token(credentials.credentials)
        ):
            return "authenticated-client"

        session_id = request.cookies.get(SESSION_COOKIE_NAME)
        if self.verify_session(session_id):
            return "authenticated-session"

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )
