"""Unit tests for StreamingSecurity, WebCredentialStore, and platform valet detection."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from spycam.streaming.credentials import (
    WebCredentialStore,
    detect_platform_valet,
)
from spycam.streaming.security import (
    MINIMUM_TOKEN_LENGTH,
    SESSION_COOKIE_NAME,
    TOKEN_ENVIRONMENT_VARIABLE,
    StreamingSecurity,
)


VALID_TOKEN = "A" * MINIMUM_TOKEN_LENGTH


class TestStreamingSecurityAndCredentials(unittest.TestCase):
    """Validate bearer tokens, Linux scrypt credential store, valet detection, and sessions."""

    def test_rejects_short_token(self) -> None:
        with self.assertRaises(ValueError):
            StreamingSecurity(token="too-short")

    def test_verify_token_uses_valid_token(self) -> None:
        with TemporaryDirectory() as tmp:
            store = WebCredentialStore(Path(tmp) / "creds.json")
            security = StreamingSecurity(token=VALID_TOKEN, credential_store=store)
            self.assertTrue(security.is_configured)
            self.assertTrue(security.verify_token(VALID_TOKEN))
            self.assertFalse(security.verify_token("B" * MINIMUM_TOKEN_LENGTH))
            self.assertFalse(security.verify_token(""))

    def test_unconfigured_token_and_store_returns_503(self) -> None:
        with TemporaryDirectory() as tmp:
            store = WebCredentialStore(Path(tmp) / "missing_creds.json")
            with patch.dict(os.environ, {}, clear=True):
                os.environ.pop(TOKEN_ENVIRONMENT_VARIABLE, None)
                security = StreamingSecurity(credential_store=store)

            app = FastAPI()

            @app.get("/protected", dependencies=[Depends(security.require_auth)])
            async def protected() -> dict[str, bool]:
                return {"ok": True}

            client = TestClient(app)
            resp = client.get("/protected", headers={"Authorization": f"Bearer {VALID_TOKEN}"})
            self.assertEqual(resp.status_code, 503)

    def test_missing_or_invalid_token_returns_401(self) -> None:
        with TemporaryDirectory() as tmp:
            store = WebCredentialStore(Path(tmp) / "creds.json")
            security = StreamingSecurity(token=VALID_TOKEN, credential_store=store)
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

    def test_web_credential_store_hashes_and_verifies_password(self) -> None:
        with TemporaryDirectory() as tmp:
            cred_path = Path(tmp) / "web_credentials.json"
            store = WebCredentialStore(cred_path)
            self.assertFalse(store.is_configured)

            valet = store.set_password("CorrectHorseBatteryStaple!")
            self.assertTrue(store.is_configured)
            self.assertTrue(valet.platform)
            self.assertTrue(valet.service_name)
            raw_text = cred_path.read_text(encoding="utf-8")
            self.assertNotIn("CorrectHorseBatteryStaple!", raw_text)
            self.assertIn("scrypt", raw_text)

            self.assertTrue(store.verify_password("CorrectHorseBatteryStaple!"))
            self.assertFalse(store.verify_password("WrongPassword"))

    def test_detect_platform_valet_backends(self) -> None:
        with patch("spycam.streaming.credentials.sys.platform", "linux"), \
             patch("spycam.streaming.credentials.platform.system", return_value="Linux"), \
             patch.dict(os.environ, {"XDG_CURRENT_DESKTOP": "KDE", "DBUS_SESSION_BUS_ADDRESS": "unix:path=/tmp/bus"}), \
             patch("spycam.streaming.credentials.shutil.which", side_effect=lambda b: "/usr/bin/kwallet-query" if b == "kwallet-query" else None):
            valet = detect_platform_valet("/tmp/test_creds.json")
            self.assertEqual(valet.platform, "linux")
            self.assertEqual(valet.service_name, "kde-kwallet")
            self.assertTrue(valet.session_available)

        with patch("spycam.streaming.credentials.sys.platform", "darwin"), \
             patch("spycam.streaming.credentials.platform.system", return_value="Darwin"), \
             patch("spycam.streaming.credentials.shutil.which", return_value="/usr/bin/security"):
            valet = detect_platform_valet("/tmp/test_creds.json")
            self.assertEqual(valet.platform, "darwin")
            self.assertEqual(valet.service_name, "macos-keychain")

    def test_session_lifecycle(self) -> None:
        with TemporaryDirectory() as tmp:
            store = WebCredentialStore(Path(tmp) / "creds.json")
            store.set_password("MyStrongPass123!")
            security = StreamingSecurity(credential_store=store)
            sid = security.create_session()
            self.assertTrue(security.verify_session(sid))
            security.revoke_session(sid)
            self.assertFalse(security.verify_session(sid))
            self.assertEqual(SESSION_COOKIE_NAME, "spycam_session")


if __name__ == "__main__":
    unittest.main()
