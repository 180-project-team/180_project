"""Registration and access-token routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.security import OAuth2PasswordRequestForm

from app.api.dependencies.auth import (
    TOKEN_URL,
    authentication_failed,
    authentication_unavailable,
)
from app.api.dependencies.providers import get_auth_service
from app.api.endpoints.auth.schemas import (
    RegisterRequest,
    RegisterResponse,
    TokenResponse,
)
from app.api.validation import PublicValidationRoute
from app.modules.auth.service import (
    AuthenticationFailed,
    AuthenticationUnavailable,
    AuthService,
    UserAlreadyExists,
)


router = APIRouter(tags=["Авторизация"], route_class=PublicValidationRoute)


@router.post(
    TOKEN_URL,
    response_model=TokenResponse,
    summary="Получение токена доступа",
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "description": "Неверные учётные данные.",
            "headers": {"WWW-Authenticate": {"schema": {"type": "string"}}},
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Конфигурация авторизации или хранилище пользователей недоступны.",
        },
    },
)
def issue_token(
    response: Response,
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    service: Annotated[AuthService, Depends(get_auth_service)],
) -> TokenResponse:
    """Принимает username и password в форме application/x-www-form-urlencoded."""
    try:
        token = service.login(form.username, form.password)
    except AuthenticationFailed:
        raise authentication_failed("Invalid username or password") from None
    except AuthenticationUnavailable:
        raise authentication_unavailable() from None
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return TokenResponse(access_token=token)


@router.post(
    "/auth/register",
    status_code=status.HTTP_201_CREATED,
    response_model=RegisterResponse,
    summary="Регистрация пользователя",
    responses={
        status.HTTP_409_CONFLICT: {"description": "Логин уже занят."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Хранилище пользователей недоступно.",
        },
    },
)
def register(
    data: RegisterRequest,
    service: Annotated[AuthService, Depends(get_auth_service)],
) -> RegisterResponse:
    try:
        user = service.register(data.username, data.password)
    except UserAlreadyExists:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Username already exists"
        ) from None
    except AuthenticationUnavailable:
        raise authentication_unavailable() from None
    return RegisterResponse(id=user.id, username=user.username)
