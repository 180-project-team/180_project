"""Issue access tokens from OAuth2 password form submissions."""

from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from fastapi.security import OAuth2PasswordRequestForm

from app.api.dependencies.auth import (
    TOKEN_URL,
    authentication_failed,
    authentication_unavailable,
)
from app.api.dependencies.providers import get_auth_service
from app.api.endpoints.auth.schemas import TokenResponse
from app.modules.auth.service import (
    AuthenticationFailed,
    AuthenticationUnavailable,
    AuthService,
)


class LoginRoute(APIRoute):
    """Retain validation locations and messages while removing submitted values."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handler = super().get_route_handler()

        async def validate_form(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as exc:
                errors = [
                    {"type": error["type"], "loc": error["loc"], "msg": error["msg"]}
                    for error in exc.errors()
                ]
                return await request_validation_exception_handler(
                    request, RequestValidationError(errors)
                )

        return validate_form


router = APIRouter(tags=["Авторизация"], route_class=LoginRoute)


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
