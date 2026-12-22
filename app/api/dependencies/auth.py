"""OAuth2 dependency for protected routes."""

from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from app.api.dependencies.providers import get_auth_service
from app.modules.auth.service import (
    AuthenticationFailed,
    AuthenticationUnavailable,
    AuthService,
    CurrentUser,
)

TOKEN_URL = "/auth/token"
oauth2_scheme = OAuth2PasswordBearer(tokenUrl=TOKEN_URL)


def authentication_failed(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def authentication_unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Authentication service unavailable",
    )


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    service: Annotated[AuthService, Depends(get_auth_service)],
) -> CurrentUser:
    try:
        return service.resolve_user(token)
    except AuthenticationFailed:
        raise authentication_failed("Invalid authentication token") from None
    except AuthenticationUnavailable:
        raise authentication_unavailable() from None
