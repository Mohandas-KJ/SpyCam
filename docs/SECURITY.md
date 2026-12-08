# SpyCam Security Guide

## Authentication Model

- All requests to `/stream` require an `Authorization: Bearer <token>` header.
- The expected token is read exclusively from the `SPYCAM_ACCESS_TOKEN` environment variable (`StreamingSecurity` in `spycam/streaming/security.py`).
- Tokens must be at least **32 characters** long (`MINIMUM_TOKEN_LENGTH = 32`); shorter tokens raise an error at startup.
- Tokens are verified in constant time using `secrets.compare_digest`.
- If `SPYCAM_ACCESS_TOKEN` is unset, `/stream` rejects all requests with HTTP `503 Service Unavailable`—it never falls back to open access.
- Tokens are never written to logs, `config.yaml`, `runtime.json`, or SQLite.

## Generating a Token

```bash
export SPYCAM_ACCESS_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
```

## Network Exposure Rules

- By default, SpyCam binds strictly to `127.0.0.1:8080`.
- Non-loopback binding (e.g., `0.0.0.0` or a LAN IP) is rejected with `StreamingServerError` unless `--allow-remote` is explicitly passed.
- HTTP Bearer authentication does **not** encrypt traffic in transit. Do not expose SpyCam directly to untrusted networks or the public internet; use an SSH tunnel, VPN (e.g., WireGuard/Tailscale), or a TLS-terminating reverse proxy with firewall rules.

## Privacy & Transparency

- SpyCam runs as a visible foreground process (`spycam start`), logs startup/capture/streaming events to `~/SpyCam/logs/spycam.log`, and performs no hidden persistence or automatic router port forwarding.
