"""Authentication and token validation service."""

import hashlib
import hmac
import time


class TokenError(Exception):
    """Raised when a token fails signature, expiration, or replay checks."""


class TokenService:
    """Manages HMAC-signed session tokens, revocation, and replay prevention."""

    def __init__(self, secret_key: str, ttl_seconds: int = 3600) -> None:
        self.secret_key = secret_key.encode("utf-8")
        self.ttl_seconds = ttl_seconds
        self.revoked_tokens: set[str] = set()
        self.used_nonces: set[str] = set()

    def issue_token(self, user_id: str, nonce: str) -> str:
        """Issue a signed token embedding user_id, timestamp, and unique nonce."""
        issued_at = int(time.time())
        payload = f"{user_id}:{issued_at}:{nonce}"
        sig = hmac.new(self.secret_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{payload}:{sig}"

    def verify_token(self, token: str) -> dict[str, str | int]:
        """Validates token signature and checks whether the token has expired or been revoked."""
        if token in self.revoked_tokens:
            raise TokenError("Token has been revoked")

        parts = token.split(":")
        if len(parts) != 4:
            raise TokenError("Malformed token format")

        user_id, ts_str, nonce, provided_sig = parts
        payload = f"{user_id}:{ts_str}:{nonce}"
        expected_sig = hmac.new(self.secret_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()

        if not hmac.compare_digest(provided_sig, expected_sig):
            raise TokenError("Invalid token signature")

        if int(time.time()) - int(ts_str) > self.ttl_seconds:
            raise TokenError("Token has expired")

        if nonce in self.used_nonces:
            raise TokenError("Replay attack detected: nonce already consumed")
        self.used_nonces.add(nonce)

        return {"user_id": user_id, "issued_at": int(ts_str), "nonce": nonce}

    def revoke_token(self, token: str) -> None:
        """Add a token to the revocation blacklist."""
        self.revoked_tokens.add(token)
