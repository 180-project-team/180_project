"""Verify credentials and resolve authenticated users without HTTP dependencies."""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from secrets import token_urlsafe
from typing import Protocol, TypeGuard

import jwt
from pwdlib import PasswordHash
from pwdlib.exceptions import HashVerificationError, UnknownHashError

JWT_ALGORITHM = "HS256"
TOKEN_LIFETIME = timedelta(minutes=30)
password_hash = PasswordHash.recommended()


class AuthenticationFailed(Exception):
    """Credentials or token could not identify an active user."""


class AuthenticationUnavailable(Exception):
    """Authentication configuration or storage is unavailable."""


class UserAlreadyExists(Exception):
    """The username is already registered."""


@dataclass(frozen=True)
class UserAccount:
    id: str
    username: str
    password_hash: str = field(repr=False)
    is_active: bool = True


@dataclass(frozen=True)
class CurrentUser:
    id: str
    username: str


class UserStore(Protocol):
    """Return canonical string IDs and raise AuthenticationUnavailable on storage failures."""

    def find_by_username(self, username: str) -> UserAccount | None: ...

    def create_user(self, username: str, password_hash: str) -> UserAccount | None: ...

    def find_by_subject(self, subject: str) -> UserAccount | None:
        """Convert the subject to the DB ID type. Return None for invalid or unknown IDs."""
        ...


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    return password_hash.hash(token_urlsafe())


def _verify_password(password: str, account: UserAccount | None) -> bool:
    dummy_hash = _dummy_hash()
    try:
        return password_hash.verify(
            password, account.password_hash if account else dummy_hash
        )
    except (UnknownHashError, HashVerificationError):
        password_hash.verify(password, dummy_hash)
        return False


def _valid_subject(subject: object) -> TypeGuard[str]:
    return (
        isinstance(subject, str)
        and bool(subject)
        and subject == subject.strip()
        and subject.isprintable()
    )


@dataclass(frozen=True)
class AuthService:
    users: UserStore | None
    secret: str | None = field(repr=False)

    def register(self, username: str, password: str) -> CurrentUser:
        account = self._require_store().create_user(
            username, password_hash.hash(password)
        )
        if account is None:
            raise UserAlreadyExists
        return CurrentUser(id=account.id, username=account.username)

    def login(self, username: str, password: str) -> str:
        secret = self._require_secret()
        account = self._require_store().find_by_username(username)
        password_valid = _verify_password(password, account)
        if account is None or not password_valid or not account.is_active:
            raise AuthenticationFailed
        if not _valid_subject(account.id):
            raise AuthenticationUnavailable
        try:
            return jwt.encode(
                {"sub": account.id, "exp": datetime.now(UTC) + TOKEN_LIFETIME},
                secret,
                algorithm=JWT_ALGORITHM,
            )
        except jwt.InvalidKeyError as exc:
            raise AuthenticationUnavailable from exc

    def resolve_user(self, token: str) -> CurrentUser:
        secret = self._require_secret()
        try:
            claims = jwt.decode(
                token,
                secret,
                algorithms=[JWT_ALGORITHM],
                options={"require": ["sub", "exp"]},
            )
        except jwt.InvalidTokenError as exc:
            raise AuthenticationFailed from exc
        except jwt.InvalidKeyError as exc:
            raise AuthenticationUnavailable from exc

        subject = claims["sub"]
        if not _valid_subject(subject) or type(claims["exp"]) is not int:
            raise AuthenticationFailed
        account = self._require_store().find_by_subject(subject)
        if account is None or not account.is_active or account.id != subject:
            raise AuthenticationFailed
        return CurrentUser(id=account.id, username=account.username)

    def _require_secret(self) -> str:
        if self.secret is None or not self.secret.strip():
            raise AuthenticationUnavailable
        return self.secret

    def _require_store(self) -> UserStore:
        if self.users is None:
            raise AuthenticationUnavailable
        return self.users
