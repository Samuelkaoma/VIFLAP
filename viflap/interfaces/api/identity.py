"""Who is calling, established from something the caller cannot make up.

A request carries ``Authorization: Bearer <token>``. The token is a JSON Web
Token signed with HMAC-SHA256, so whoever holds the key (a sign-in service or
an authenticating proxy) vouches for the name and roles inside it. Changing
either breaks the signature.

Only the standard library is used, and only one algorithm is accepted. The
token's own header is never trusted to choose how the token is checked: letting
it do so is the best-known way to forge one.

What this does not do: it does not check passwords, keep a list of staff, or
revoke a token before it expires. Those belong to the service that signs the
tokens, so tokens should be short-lived.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from viflap.domain.errors import AuthorityViolation, IdentityNotVerified, ViflapError
from viflap.domain.governance import AnalystRole, Principal

__all__ = [
    "DemonstrationIdentities",
    "DemonstrationIdentity",
    "IssuedToken",
    "SignedIdentityResolver",
    "issue_token",
]

AUDIENCE: Final = "viflap"
MINIMUM_KEY_BYTES: Final = 32
MAXIMUM_TOKEN_CHARACTERS: Final = 4096


def _encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _decode(part: str) -> bytes:
    padded = part + "=" * (-len(part) % 4)
    return base64.b64decode(padded, altchars=b"-_", validate=True)


def _sign(key: bytes, signed: str) -> bytes:
    return hmac.new(key, signed.encode("ascii"), hashlib.sha256).digest()


def _require_strong(key: bytes) -> bytes:
    if len(key) < MINIMUM_KEY_BYTES:
        raise ValueError(
            f"the signing key must be at least {MINIMUM_KEY_BYTES} bytes; a shorter "
            f"one can be guessed, and whoever guesses it can be anyone"
        )
    return key


def issue_token(
    key: bytes,
    subject: str,
    *,
    roles: Iterable[AnalystRole],
    lifetime_seconds: float,
    now: float,
    audience: str = AUDIENCE,
) -> str:
    """Sign a token naming one person and their roles."""
    header = {"alg": "HS256", "typ": "JWT"}
    claims = {
        "sub": subject,
        "roles": sorted(role.value for role in roles),
        "aud": audience,
        "iat": int(now),
        "exp": int(now + lifetime_seconds),
    }
    signed = ".".join(
        _encode(json.dumps(part, separators=(",", ":")).encode("utf-8"))
        for part in (header, claims)
    )
    return f"{signed}.{_encode(_sign(_require_strong(key), signed))}"


class SignedIdentityResolver:
    """Resolves a principal from a signed bearer token, or refuses."""

    def __init__(
        self,
        key: bytes,
        *,
        audience: str = AUDIENCE,
        now: Callable[[], float] = time.time,
    ) -> None:
        self._key = _require_strong(key)
        self._audience = audience
        self._now = now

    def resolve(self, headers: Mapping[str, str]) -> Principal:
        scheme, _, token = headers.get("authorization", "").partition(" ")
        token = token.strip()
        if scheme.lower() != "bearer" or not token:
            raise IdentityNotVerified("no signed identity was supplied with this request")

        claims = self._verified_claims(token)
        if claims.get("aud") != self._audience:
            raise IdentityNotVerified("this identity was issued for another service")
        expires = claims.get("exp")
        if isinstance(expires, bool) or not isinstance(expires, (int, float)):
            raise IdentityNotVerified("this identity carries no expiry time")
        if expires <= self._now():
            raise IdentityNotVerified("this sign-in has expired")

        subject, names = claims.get("sub"), claims.get("roles")
        if not isinstance(subject, str) or not isinstance(names, list):
            raise IdentityNotVerified("this identity names no person or no roles")
        try:
            return self._principal(subject.strip(), names)
        except ViflapError as exc:
            # The signature holds, so the name is known. Only the roles are refused.
            exc.verified_actor = subject.strip()
            raise

    @staticmethod
    def _principal(subject: str, names: list[Any]) -> Principal:
        try:
            roles = frozenset(AnalystRole(name) for name in names)
        except ValueError as exc:
            raise IdentityNotVerified("this identity carries an unknown role") from exc
        return Principal(identifier=subject, roles=roles)

    def _verified_claims(self, token: str) -> dict[str, Any]:
        """The token's contents, read only once its signature has been checked."""
        malformed = "the signed identity could not be verified"
        parts = token.split(".")
        if len(token) > MAXIMUM_TOKEN_CHARACTERS or len(parts) != 3:
            raise IdentityNotVerified(malformed)
        try:
            expected = _sign(self._key, f"{parts[0]}.{parts[1]}")
            if not hmac.compare_digest(expected, _decode(parts[2])):
                raise IdentityNotVerified(malformed)
            header, claims = (json.loads(_decode(part)) for part in parts[:2])
        except ValueError as exc:
            raise IdentityNotVerified(malformed) from exc
        if not isinstance(header, dict) or header.get("alg") != "HS256":
            raise IdentityNotVerified(malformed)
        if not isinstance(claims, dict):
            raise IdentityNotVerified(malformed)
        return claims


@dataclass(frozen=True, slots=True)
class DemonstrationIdentity:
    identifier: str
    role: AnalystRole
    description: str


@dataclass(frozen=True, slots=True)
class IssuedToken:
    token: str
    identity: DemonstrationIdentity
    expires_at: float


class DemonstrationIdentities(SignedIdentityResolver):
    """Two fixed, invented people anyone may sign in as.

    This is **not** access control: there is no password. It exists so the
    demonstration can show the separation of duties working, with one person who
    may search and another who may read the trail. The key is made at random when
    the process starts, so a token from one run is worthless in the next and in
    any other deployment.
    """

    LIFETIME_SECONDS: Final = 8 * 3600
    IDENTITIES: Final = (
        DemonstrationIdentity(
            "demo-investigator",
            AnalystRole.INVESTIGATOR,
            "Searches and compares incidents. Cannot read the audit trail.",
        ),
        DemonstrationIdentity(
            "demo-auditor",
            AnalystRole.OVERSIGHT_AUDITOR,
            "Reads and checks the audit trail. Cannot search.",
        ),
    )

    def __init__(self) -> None:
        super().__init__(secrets.token_bytes(MINIMUM_KEY_BYTES))

    def issue(self, identifier: str) -> IssuedToken:
        for identity in self.IDENTITIES:
            if identity.identifier == identifier:
                break
        else:
            raise AuthorityViolation("there is no such demonstration sign-in")
        now = self._now()
        return IssuedToken(
            token=issue_token(
                self._key,
                identity.identifier,
                roles=[identity.role],
                lifetime_seconds=self.LIFETIME_SECONDS,
                now=now,
            ),
            identity=identity,
            expires_at=now + self.LIFETIME_SECONDS,
        )
