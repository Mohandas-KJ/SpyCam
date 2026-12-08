"""Unit tests for StreamingSecurity bearer token authentication."""

import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient

from spycam.streaming.security import (
    MINIMUM_TOKEN_LENGTH,
    TOKEN_ENVIRONMENT_VARIABLE,
    StreamingSecurity,
)


VALID_TOKEN = "A" * MINIMUM_TOKEN_LENGTH


class TestStreamingSecurity(unittest.TestCase):
    """Validate token length enforcement, constant-time checks, and FastAPI responses."""

    def test_rejects_short_token(self) -> None:
        with self.assertRaises(ValueError):
            StreamingSecurity(token="too-short")

    def test_verify_token_uses_valid_token(self) -> None:
        security = StreamingSecurity(token=VALID_TOKEN)
        self.assertTrue(security.is_configured)
        self.assertTrue(security.verify_token(VALID_TOKEN))
        self.assertFalse(security.verify_token("B" * MINIMUM_TOKEN_LENGTH))
        self.assertFalse(security.verify_token(""))

    def test_unconfigured_token_returns_503(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop(TOKEN_ENVIRONMENT_VARIABLE, None)
            security = StreamingSecurity()

        app = FastAPI()

        @app.get("/protected", dependencies=[Depends(security.require_auth)])
        async def protected() -> dict[str, bool]:
            return {"ok": True}

        client = TestClient(app)
        resp = client.get("/protected", headers={"Authorization": f"Bearer {VALID_TOKEN}"})
        self.assertEqual(resp.status_code, 503)

    def test_missing_or_invalid_token_returns_401(self) -> None:
        security = StreamingSecurity(token=VALID_TOKEN)
        app = FastAPI()

        @app.get("/protected", dependencies=[Depends(security.require_auth)])
        async def protected() -> dict[str, bool]:
            return {"ok": True}

        client = TestClient(app)
        self.assertEqual(client.get("/protected").status_code, 401)
        self.assertEqual(
            client.get("/protected", headers={"Authorization": "Bearer wrong"}).status_code,
            401,
        )
        ok_resp = client.get(
            "/protected",
            headers={"Authorization": f"Bearer {VALID_TOKEN}"},
        )
        self.assertEqual(ok_resp.status_code, 200)
        self.assertEqual(ok_resp.json(), {"ok": True})


if __name__ == "__main__":
    unittest.main()
