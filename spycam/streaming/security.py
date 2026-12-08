"""
SpyCam - Streaming Security

Provides bearer-token authentication for protected streaming
endpoints. The access token is supplied through an environment
variable and is never stored in source code or logged.
"""

import logging
import os
import secrets

from fastapi import HTTPException, Request, status
from fastapi.security import HTTPBearer

from spycam.utils.logger import get_logger


TOKEN_ENVIRONMENT_VARIABLE = "SPYCAM_ACCESS_TOKEN"
MINIMUM_TOKEN_LENGTH = 32


class StreamingSecurity:
    """Authenticates requests to SpyCam streaming endpoints."""

    def __init__(
        self,
        token: str | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.logger = logger or get_logger("streaming.security")
        self._bearer_scheme = HTTPBearer(auto_error=False)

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
            self.logger.info("Streaming authentication configured.")
        else:
            self.logger.warning(
                "Streaming access token is not configured. "
                "Protected requests will be rejected."
            )

    @property
    def is_configured(self) -> bool:
        """Return True if a valid-length access token is configured."""
        return self._access_token is not None

    def verify_token(self, token: str) -> bool:
        """
        Compare a supplied token against the configured token using
        constant-time comparison.
        """
        if not self._access_token or not token:
            return False

        return secrets.compare_digest(self._access_token, token)

    async def require_auth(self, request: Request) -> str:
        """
        FastAPI dependency that requires valid bearer authentication.

        Raises:
            HTTPException: 503 if token is unconfigured, 401 if invalid/missing.
        """
        if not self._access_token:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Streaming authentication is not configured.",
            )

        credentials = await self._bearer_scheme(request)

        if (
            credentials is None
            or credentials.scheme.lower() != "bearer"
            or not self.verify_token(credentials.credentials)
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing access token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        return "authenticated-client"
