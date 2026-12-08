# SpyCam Security Guide

## Authentication Model

SpyCam supports two authentication methods, and `/stream` rejects all requests (`503 Service Unavailable`) until at least one is configured:

1. **System Web Password (`sudo spycam web config`):**
   - Requires administrator privileges (`sudo`, `os.geteuid() == 0`).
   - Detects the host platform (`linux`, `darwin`, `windows`) and available credential/valet service (`freedesktop-secret-service`, `kde-kwallet`, `systemd-creds`, `linux-system-store`, `macos-keychain`, `windows-credential-manager`).
   - Prompts twice with hidden input (like `passwd`) and stores a **salted `scrypt` password hash** (`n=16384, r=8, p=1`) in `/etc/spycam/web_credentials.json` (`0640` root + invoking `SUDO_GID`, or `0600` root-only). Plaintext passwords are never saved to disk.
   - The web interface (`GET /`) displays a password login prompt, submits `POST /login` for server-side verification, and issues an `HttpOnly`, `SameSite=Strict` session cookie (`spycam_session`) for `/stream`.

2. **API Bearer Token (`SPYCAM_ACCESS_TOKEN`):**
   - Optional environment variable (`>= 32` characters) verified in constant time via `secrets.compare_digest` for headless/CLI streaming clients (`Authorization: Bearer ...`).
   - Never stored in source code, `config.yaml`, `runtime.json`, SQLite, or logs.

## Network Exposure Rules

- By default, `config.yaml` binds the web server to `0.0.0.0:8080`.
- If unconfigured, `/login` and `/stream` return `503` and refuse all access.
- HTTP traffic is unencrypted on its own. When exposing SpyCam beyond localhost, place it behind a VPN (WireGuard/Tailscale), SSH tunnel, or TLS reverse proxy with firewall rules.

## Privacy & Transparency

- SpyCam runs as a visible foreground process (`spycam start`), logs startup/capture/streaming/login events to `~/SpyCam/logs/spycam.log`, and performs no hidden persistence or automatic router port forwarding.
