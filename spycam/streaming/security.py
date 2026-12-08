
"""
SpyCam - Streaming Security

Provides bearer-token authentication for protected streaming
endpoints. The access token is supplied through an environment
variable and is never stored in source code or logged.
"""

import logging
import os
import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)

from spycam.utils.logger import get_logger


TOKEN_ENVIRONMENT_VARIABLE = "SPYCAM_ACCESS_TOKEN"
MINIMUM_TOKEN_LENGTH = 32


class StreamingSecurity:
    """Authenticates requests to SpyCam streaming endpoints."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
    ) -> None:
        self.logger = logger or get_logger("streaming.security")

        self._bearer_scheme = HTTPBearer(
            auto_error=False,
        )

        self._access_token = os.environ.get(
            TOKEN_ENVIRONMENT_VARIABLE
        )

        if self._access_token:
            if len(self._access_token) < MINIMUM_TOKEN_LENGTH:
                raise ValueError(
                    f"{TOKEN_ENVIRONMENT_VARIABLE} must contain "
                    f"at least {MINIMUM_TOKEN_LENGTH} characters."
                )

            self.logger.info(
                "Streaming authentication configured."
            )
        else:
            self.logger.warning(
                "Streaming access token is not configured. "
                "Protected requests will be rejected."
            )

    def verify_token(self, token: str) -> bool:
        """
        Compare a supplied token against the configured token.

        Uses constant-time comparison to reduce timing-based
        token comparison attacks.
        """

        if not self._access_token or not token:
            return False

        return secrets.compare_digest(
            self._access_token,
            token,
        )

    async def require_auth(
        self,
        credentials: HTTPAuthorizationCredentials | None = Depends(
            HTTPBearer(auto_error=False)
        ),
    ) -> str:
        """
        FastAPI dependency that requires valid bearer authentication.

        Returns:
            The authenticated identity label.

        Raises:
            HTTPException: If authentication is unavailable or invalid.
        """

        if not self._access_token:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Streaming authentication is not configured.",
            )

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
