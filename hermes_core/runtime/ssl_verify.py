"""Pure, zero-env, per-client TLS context construction for ``hermes-core``.

Harvested from Hermes's ``agent/ssl_verify.py``, adapted for an embeddable
enterprise SDK:
- NEVER reads ``os.environ`` (no ambient ``SSL_CERT_FILE`` / ``REQUESTS_CA_BUNDLE``).
- NEVER monkeypatches global ``ssl.SSLContext`` at import time.
- Uses ``truststore.SSLContext`` per client when ``truststore`` is installed so
  corporate MDM / OS root certificates verify out of the box without mutating
  the host application's global SSL configuration.
- An explicit ``ca_bundle`` REPLACES OS trust using the stdlib ``ssl.SSLContext``
  so a pinned/private CA bundle cannot silently fall back to ambient OS roots.
"""

from __future__ import annotations

import logging
import ssl
from pathlib import Path
from typing import Any

__all__ = [
    "build_ssl_context",
    "resolve_httpx_verify",
]

logger = logging.getLogger(__name__)


def _coerce_insecure(value: Any) -> bool:
    if value is False:
        return True
    if isinstance(value, str) and value.strip().lower() in {"false", "0", "no", "off"}:
        return True
    return False


def _create_platform_context(*, use_truststore: bool) -> ssl.SSLContext:
    if use_truststore:
        try:
            import truststore  # type: ignore[import-untyped]

            return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except Exception as exc:
            logger.debug("truststore unavailable (%s); falling back to stdlib SSLContext", exc)

    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    # If OpenSSL has no default root certificates loaded (e.g. minimal container),
    # fall back to certifi if installed.
    try:
        has_certs = bool(ctx.cert_store_stats().get("x509_ca", 0))
    except Exception:
        has_certs = True
    if not has_certs:
        try:
            import certifi

            bundle = certifi.where()
            if bundle and Path(bundle).is_file():
                ctx.load_verify_locations(cafile=bundle)
        except Exception:
            pass
    return ctx


def _load_client_cert(
    ctx: ssl.SSLContext,
    client_cert: str | Path | tuple[str | Path, str | Path],
) -> None:
    if isinstance(client_cert, tuple):
        certfile, keyfile = client_cert
        ctx.load_cert_chain(certfile=str(certfile), keyfile=str(keyfile))
    else:
        ctx.load_cert_chain(certfile=str(client_cert))


def build_ssl_context(
    *,
    ca_bundle: str | Path | None = None,
    verify: bool | str | Path | ssl.SSLContext = True,
    client_cert: str | Path | tuple[str | Path, str | Path] | None = None,
    use_truststore: bool = True,
) -> bool | ssl.SSLContext:
    """Build a fresh, per-client TLS context or ``False`` (when verification is disabled).

    Rules:
    1. If ``verify`` is already an ``ssl.SSLContext``, return it (rejecting
       ``client_cert`` to avoid mutating a caller-owned context).
    2. If ``verify`` is ``False`` (or ``"false"``/``"0"``/``"no"``/``"off"``),
       disable certificate verification (returning ``False`` when no mTLS
       ``client_cert`` is given, or an unverified ``SSLContext`` carrying the
       client cert).
    3. If ``ca_bundle`` (or a path string passed as ``verify``) is provided,
       verify the path exists and construct a stdlib ``ssl.SSLContext`` trusting
       ONLY that CA bundle.
    4. Otherwise construct a platform-trust context via ``truststore`` (when
       installed and enabled) or OpenSSL / ``certifi``.
    """
    if isinstance(verify, ssl.SSLContext):
        if client_cert is not None:
            raise ValueError("Cannot attach client_cert to an already-constructed SSLContext")
        return verify

    insecure = _coerce_insecure(verify)
    if insecure:
        logger.warning(
            "TLS certificate verification DISABLED (verify=False) — intended for local development only."
        )
        if client_cert is None:
            return False
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        _load_client_cert(ctx, client_cert)
        return ctx

    explicit_ca: Path | None = None
    if ca_bundle is not None and str(ca_bundle).strip():
        explicit_ca = Path(str(ca_bundle).strip())
    elif isinstance(verify, (str, Path)) and str(verify).strip():
        raw = str(verify).strip()
        if raw.lower() not in {"true", "1", "yes", "on"}:
            explicit_ca = Path(raw)

    if explicit_ca is not None:
        resolved = explicit_ca.expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"CA bundle path does not exist: {explicit_ca}")
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.load_verify_locations(cafile=str(resolved.resolve()))
    else:
        ctx = _create_platform_context(use_truststore=use_truststore)

    if client_cert is not None:
        _load_client_cert(ctx, client_cert)
    return ctx


def resolve_httpx_verify(
    *,
    ca_bundle: str | Path | None = None,
    ssl_verify: bool | str | Path | ssl.SSLContext = True,
    client_cert: str | Path | tuple[str | Path, str | Path] | None = None,
    use_truststore: bool = True,
) -> bool | ssl.SSLContext:
    """Resolve an ``httpx``-compatible ``verify=`` value from explicit provider config."""
    return build_ssl_context(
        ca_bundle=ca_bundle,
        verify=ssl_verify,
        client_cert=client_cert,
        use_truststore=use_truststore,
    )
