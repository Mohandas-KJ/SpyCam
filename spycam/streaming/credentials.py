"""
SpyCam - Platform Valet Detection & Safe Web Credential Store

Detects the host platform and available system credential ("valet")
service (Freedesktop Secret Service, KDE KWallet, systemd-creds,
macOS Keychain, or Windows Credential Manager), and stores salted
scrypt password hashes for the web interface in a root-managed Linux
credential file (/etc/spycam/web_credentials.json).
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import secrets
import shutil
import subprocess
import sys

from spycam.utils.logger import get_logger


DEFAULT_CREDENTIALS_PATH = Path("/etc/spycam/web_credentials.json")
CREDENTIALS_ENV_VAR = "SPYCAM_CREDENTIALS_FILE"
MINIMUM_PASSWORD_LENGTH = 8
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1


class CredentialStoreError(Exception):
    """Raised when reading or writing web credentials fails."""


@dataclass(frozen=True)
class ValetServiceInfo:
    """Detected platform and system credential/valet service metadata."""

    platform: str
    desktop: str | None
    service_name: str
    binary_path: str | None
    session_available: bool
    store_path: Path


def get_credentials_path(path: Path | str | None = None) -> Path:
    """Resolve the system web credentials file path."""
    if path is not None:
        return Path(path)
    env_override = os.environ.get(CREDENTIALS_ENV_VAR)
    if env_override:
        return Path(env_override)
    return DEFAULT_CREDENTIALS_PATH


def detect_platform_valet(
    credentials_path: Path | str | None = None,
) -> ValetServiceInfo:
    """
    Determine the operating system platform and corresponding system
    credential ("valet") service.
    """
    resolved_path = get_credentials_path(credentials_path)
    sys_platform = sys.platform.lower()
    os_name = platform.system().lower()
    desktop = os.environ.get("XDG_CURRENT_DESKTOP") or os.environ.get("DESKTOP_SESSION")
    has_dbus = bool(os.environ.get("DBUS_SESSION_BUS_ADDRESS"))

    if sys_platform.startswith("linux") or os_name == "linux":
        desktop_lower = (desktop or "").lower()
        kwallet_bin = shutil.which("kwallet-query") or shutil.which("kwalletcli")
        secret_tool_bin = shutil.which("secret-tool")
        systemd_creds_bin = shutil.which("systemd-creds")

        if "kde" in desktop_lower and kwallet_bin:
            return ValetServiceInfo(
                platform="linux",
                desktop=desktop,
                service_name="kde-kwallet",
                binary_path=kwallet_bin,
                session_available=has_dbus,
                store_path=resolved_path,
            )

        if secret_tool_bin:
            return ValetServiceInfo(
                platform="linux",
                desktop=desktop,
                service_name="freedesktop-secret-service",
                binary_path=secret_tool_bin,
                session_available=has_dbus,
                store_path=resolved_path,
            )

        if kwallet_bin:
            return ValetServiceInfo(
                platform="linux",
                desktop=desktop,
                service_name="kde-kwallet",
                binary_path=kwallet_bin,
                session_available=has_dbus,
                store_path=resolved_path,
            )

        if systemd_creds_bin:
            return ValetServiceInfo(
                platform="linux",
                desktop=desktop,
                service_name="systemd-creds",
                binary_path=systemd_creds_bin,
                session_available=True,
                store_path=resolved_path,
            )

        return ValetServiceInfo(
            platform="linux",
            desktop=desktop,
            service_name="linux-system-store",
            binary_path=None,
            session_available=True,
            store_path=resolved_path,
        )

    if sys_platform == "darwin" or os_name == "darwin":
        return ValetServiceInfo(
            platform="darwin",
            desktop="macOS",
            service_name="macos-keychain",
            binary_path=shutil.which("security"),
            session_available=True,
            store_path=resolved_path,
        )

    if sys_platform.startswith("win") or os_name == "windows":
        return ValetServiceInfo(
            platform="windows",
            desktop="Windows",
            service_name="windows-credential-manager",
            binary_path=shutil.which("cmdkey"),
            session_available=True,
            store_path=resolved_path,
        )

    return ValetServiceInfo(
        platform=sys_platform,
        desktop=desktop,
        service_name="generic-system-store",
        binary_path=None,
        session_available=False,
        store_path=resolved_path,
    )


def _hash_password(password: str, salt: bytes | None = None) -> tuple[str, str]:
    """Derive a salted scrypt hash (returns hex salt, hex digest)."""
    salt_bytes = salt if salt is not None else os.urandom(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=32,
    )
    return salt_bytes.hex(), derived.hex()


class WebCredentialStore:
    """Stores and verifies SpyCam web interface passwords securely."""

    def __init__(
        self,
        credentials_path: Path | str | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.credentials_path = get_credentials_path(credentials_path)
        self.logger = logger or get_logger("streaming.credentials")

    @property
    def is_configured(self) -> bool:
        """Return True if a stored web credential record exists."""
        return self.credentials_path.is_file()

    def set_password(self, password: str) -> ValetServiceInfo:
        """
        Hash and persist a new web interface password to the safe Linux store,
        and register metadata with the detected platform valet service when
        an active user session is available.
        """
        if not password or len(password) < MINIMUM_PASSWORD_LENGTH:
            raise ValueError(
                f"Password must be at least {MINIMUM_PASSWORD_LENGTH} characters long."
            )

        valet = detect_platform_valet(self.credentials_path)
        salt_hex, hash_hex = _hash_password(password)

        payload = {
            "version": 1,
            "platform": valet.platform,
            "valet_service": valet.service_name,
            "algorithm": "scrypt",
            "scrypt_n": SCRYPT_N,
            "scrypt_r": SCRYPT_R,
            "scrypt_p": SCRYPT_P,
            "salt": salt_hex,
            "password_hash": hash_hex,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        try:
            parent = self.credentials_path.parent
            parent.mkdir(parents=True, exist_ok=True)
            if os.name == "posix" and os.geteuid() == 0:
                os.chmod(parent, 0o755)

            tmp_path = self.credentials_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            if os.name == "posix":
                sudo_gid = os.environ.get("SUDO_GID")
                if os.geteuid() == 0 and sudo_gid and sudo_gid.isdigit():
                    os.chown(tmp_path, 0, int(sudo_gid))
                    os.chmod(tmp_path, 0o640)
                else:
                    os.chmod(tmp_path, 0o600)

            tmp_path.replace(self.credentials_path)
        except OSError as exc:
            raise CredentialStoreError(
                f"Unable to store web credentials at {self.credentials_path}: {exc}"
            ) from exc

        self._try_sync_valet(valet, password)
        self.logger.info(
            "Web credentials updated (platform=%s, valet=%s).",
            valet.platform,
            valet.service_name,
        )
        return valet

    def verify_password(self, password: str) -> bool:
        """Verify a candidate password against the stored scrypt hash."""
        if not password or not self.credentials_path.is_file():
            return False

        try:
            data = json.loads(self.credentials_path.read_text(encoding="utf-8"))
            salt_hex = data["salt"]
            expected_hex = data["password_hash"]
            n = int(data.get("scrypt_n", SCRYPT_N))
            r = int(data.get("scrypt_r", SCRYPT_R))
            p = int(data.get("scrypt_p", SCRYPT_P))

            derived = hashlib.scrypt(
                password.encode("utf-8"),
                salt=bytes.fromhex(salt_hex),
                n=n,
                r=r,
                p=p,
                dklen=32,
            ).hex()
            return secrets.compare_digest(derived, expected_hex)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.logger.warning("Failed to verify stored web credentials: %s", exc)
            return False

    def _try_sync_valet(self, valet: ValetServiceInfo, password: str) -> None:
        """
        Best-effort store into an active desktop Secret Service / Keychain
        when a user session bus is present. Never logs or leaks the password.
        """
        if not valet.binary_path or not valet.session_available:
            return

        if valet.service_name == "freedesktop-secret-service":
            try:
                subprocess.run(
                    [
                        valet.binary_path,
                        "store",
                        "--label=SpyCam Web Password",
                        "application",
                        "spycam",
                        "account",
                        "web-admin",
                    ],
                    input=password,
                    text=True,
                    capture_output=True,
                    timeout=3,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
