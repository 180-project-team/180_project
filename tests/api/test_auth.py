from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
import pytest
from fastapi import Depends
from fastapi.testclient import TestClient

from app.api.dependencies.auth import get_current_user
from app.api.dependencies.providers import get_user_store
from app.api.endpoints.auth.schemas import TokenResponse
from app.modules.auth.service import (
    AuthenticationUnavailable,
    CurrentUser,
    UserAccount,
    password_hash,
)
from run_server import create_app

TEST_KEY = "fixture-only-jwt-key-for-api-tests-with-two-test-users-0123456789"
ALICE_PASSWORD = "fixture-alice-password"
BOB_PASSWORD = "fixture-bob-password"
ALICE_ID = "17"
BOB_ID = "03f81da6-d6fc-4326-977f-99a6e773bba3"


class FixtureUserStore:
    def __init__(self, users):
        self.accounts = {user.id: user for user in users}
        self.available = True

    def find_by_username(self, username):
        if not self.available:
            raise AuthenticationUnavailable("internal storage failure")
        return next((u for u in self.accounts.values() if u.username == username), None)

    def find_by_subject(self, subject):
        if not self.available:
            raise AuthenticationUnavailable("internal storage failure")
        return self.accounts.get(subject)


@pytest.fixture(scope="module")
def accounts():
    return [
        UserAccount(ALICE_ID, "alice", password_hash.hash(ALICE_PASSWORD)),
        UserAccount(BOB_ID, "bob", password_hash.hash(BOB_PASSWORD)),
    ]


@pytest.fixture
def store(accounts):
    return FixtureUserStore(accounts)


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("JWT_SECRET", TEST_KEY)
    monkeypatch.delenv("APP_MODE", raising=False)
    return create_app()


@pytest.fixture
def client(app, store):
    app.dependency_overrides[get_user_store] = lambda: store

    @app.get("/test-user")
    def test_user(
        user: Annotated[CurrentUser, Depends(get_current_user)],
    ) -> CurrentUser:
        return user

    with TestClient(app) as test_client:
        yield test_client


def login(client, username="alice", password=ALICE_PASSWORD):
    return client.post("/auth/token", data={"username": username, "password": password})


def authenticated_get(client, token):
    return client.get("/test-user", headers={"Authorization": f"Bearer {token}"})


def signed_token(claims=None, *, algorithm="HS256"):
    if claims is None:
        claims = {"sub": ALICE_ID, "exp": datetime.now(UTC) + timedelta(minutes=5)}
    return jwt.encode(claims, TEST_KEY, algorithm=algorithm)


def assert_unauthorized(response, detail):
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"detail": detail}


def test_login_issues_hs256_token_with_a_30_minute_lifetime(client, accounts):
    before = datetime.now(UTC).timestamp()
    response = login(client)
    after = datetime.now(UTC).timestamp()

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["pragma"] == "no-cache"
    assert set(response.json()) == {"access_token", "token_type"}
    token = TokenResponse.model_validate(response.json())
    assert token.token_type == "bearer"
    assert jwt.get_unverified_header(token.access_token)["alg"] == "HS256"
    claims = jwt.decode(token.access_token, TEST_KEY, algorithms=["HS256"])
    assert claims.keys() == {"sub", "exp"}
    assert claims["sub"] == ALICE_ID
    assert int(before + 1800) <= claims["exp"] <= int(after + 1800)
    for private_value in (ALICE_PASSWORD, accounts[0].password_hash, TEST_KEY):
        assert private_value not in response.text


def test_wrong_password_and_unknown_username_have_the_same_response(client):
    responses = [
        login(client, password="fixture-wrong-password"),
        login(client, username="unknown"),
    ]

    for response in responses:
        assert_unauthorized(response, "Invalid username or password")
    assert responses[0].content == responses[1].content


@pytest.mark.parametrize("stored_hash", ["unsupported-hash", "$argon2id$broken"])
def test_login_handles_damaged_password_hashes(client, store, stored_hash):
    store.accounts[ALICE_ID] = replace(
        store.accounts[ALICE_ID], password_hash=stored_hash
    )

    response = login(client)

    assert_unauthorized(response, "Invalid username or password")
    assert stored_hash not in response.text


@pytest.mark.parametrize("input_kind", ["missing-username", "invalid-grant", "json"])
def test_invalid_form_is_422_without_submitted_values(client, input_kind):
    if input_kind == "json":
        response = client.post(
            "/auth/token", json={"username": "alice", "password": ALICE_PASSWORD}
        )
    else:
        form = {"password": ALICE_PASSWORD}
        if input_kind == "invalid-grant":
            form.update(username="alice", grant_type=ALICE_PASSWORD)
        response = client.post("/auth/token", data=form)

    assert response.status_code == 422
    assert ALICE_PASSWORD not in response.text
    errors = response.json()["detail"]
    assert errors
    assert all(error.keys() == {"type", "loc", "msg"} for error in errors)
    if input_kind == "invalid-grant":
        assert any(error["loc"] == ["body", "grant_type"] for error in errors)


def test_missing_bearer_token_is_401(client):
    response = client.get("/test-user")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_malformed_token_is_401(client):
    assert_unauthorized(
        authenticated_get(client, "not-a-jwt"), "Invalid authentication token"
    )


def test_modified_signature_is_401(client):
    payload, signature = signed_token().rsplit(".", 1)
    changed = ("B" if signature[0] == "A" else "A") + signature[1:]

    response = authenticated_get(client, f"{payload}.{changed}")

    assert_unauthorized(response, "Invalid authentication token")


def test_expired_token_is_401(client):
    token = signed_token(
        {"sub": ALICE_ID, "exp": datetime.now(UTC) - timedelta(seconds=1)}
    )

    assert_unauthorized(
        authenticated_get(client, token), "Invalid authentication token"
    )


@pytest.mark.parametrize("missing", ["sub", "exp"])
def test_missing_jwt_claim_is_401(client, missing):
    claims = {"sub": ALICE_ID, "exp": datetime.now(UTC) + timedelta(minutes=5)}
    del claims[missing]

    assert_unauthorized(
        authenticated_get(client, signed_token(claims)), "Invalid authentication token"
    )


@pytest.mark.parametrize("subject", ["", "  ", 17, " 17", "17\x00"])
def test_invalid_jwt_subject_is_401(client, subject):
    token = signed_token(
        {"sub": subject, "exp": datetime.now(UTC) + timedelta(minutes=5)}
    )

    assert_unauthorized(
        authenticated_get(client, token), "Invalid authentication token"
    )


@pytest.mark.parametrize("expiration", ["9999999999", False, float("inf")])
def test_invalid_expiration_is_401(client, expiration):
    token = signed_token({"sub": ALICE_ID, "exp": expiration})

    assert_unauthorized(
        authenticated_get(client, token), "Invalid authentication token"
    )


def test_unsupported_jwt_algorithm_is_401(client):
    assert_unauthorized(
        authenticated_get(client, signed_token(algorithm="HS384")),
        "Invalid authentication token",
    )


def test_two_users_get_only_their_own_identity(client, accounts):
    alice = login(client).json()["access_token"]
    bob = login(client, username="bob", password=BOB_PASSWORD).json()["access_token"]

    for token, account in (
        (alice, accounts[0]),
        (bob, accounts[1]),
        (alice, accounts[0]),
    ):
        response = authenticated_get(client, token)
        assert response.status_code == 200
        assert response.json() == {"id": account.id, "username": account.username}


def test_deleted_account_makes_existing_token_invalid(client, store):
    token = login(client).json()["access_token"]
    del store.accounts[ALICE_ID]

    assert_unauthorized(
        authenticated_get(client, token), "Invalid authentication token"
    )


def test_inactive_account_cannot_log_in_or_use_a_token(client, store):
    store.accounts[ALICE_ID] = replace(store.accounts[ALICE_ID], is_active=False)

    assert_unauthorized(login(client), "Invalid username or password")
    assert_unauthorized(
        authenticated_get(client, signed_token()), "Invalid authentication token"
    )


def test_storage_failure_is_503_for_login_and_token_resolution(client, store):
    store.available = False

    for response in (login(client), authenticated_get(client, signed_token())):
        assert response.status_code == 503
        assert response.json() == {"detail": "Authentication service unavailable"}


def test_token_endpoint_without_a_store_reports_unavailability(app):
    with TestClient(app) as public_client:
        response = login(public_client)

    assert response.status_code == 503
    assert response.json() == {"detail": "Authentication service unavailable"}


def test_missing_secret_blocks_issuing_and_accepting_tokens(client, monkeypatch):
    monkeypatch.delenv("JWT_SECRET")

    for response in (login(client), authenticated_get(client, signed_token())):
        assert response.status_code == 503
        assert response.json() == {"detail": "Authentication service unavailable"}


def test_explicit_api_mode_requires_a_nonempty_secret(app, monkeypatch):
    monkeypatch.setenv("APP_MODE", "api")
    monkeypatch.setenv("JWT_SECRET", "   ")

    with pytest.raises(RuntimeError, match="JWT_SECRET is required"), TestClient(app):
        pytest.fail("API mode must fail during startup with a blank key")


def test_openapi_documents_oauth2_for_protected_routes(client):
    spec = client.get("/openapi.json").json()
    security_schemes = spec["components"]["securitySchemes"]
    (scheme_name,) = security_schemes
    scheme = security_schemes[scheme_name]
    assert scheme["type"] == "oauth2"
    assert scheme["flows"]["password"] == {"tokenUrl": "/auth/token", "scopes": {}}
    assert spec["paths"]["/test-user"]["get"]["security"] == [{scheme_name: []}]
    for method in ("get", "post"):
        assert spec["paths"]["/experiments"][method]["security"] == [{scheme_name: []}]

    operation = spec["paths"]["/auth/token"]["post"]
    assert "security" not in operation
    assert operation["tags"] == ["Авторизация"]
    assert operation["requestBody"]["content"].keys() == {
        "application/x-www-form-urlencoded"
    }
    assert operation["responses"].keys() == {"200", "401", "422", "503"}
    response_content = operation["responses"]["200"]["content"]["application/json"]
    assert response_content["schema"]["$ref"] == "#/components/schemas/TokenResponse"


def test_production_routes_remain_public_without_auth_infrastructure(app, monkeypatch):
    monkeypatch.delenv("JWT_SECRET")
    with TestClient(app) as public_client:
        assert public_client.get("/info").status_code == 200
        health = public_client.get("/health")
        assert health.status_code == 503
        assert health.json() == {
            "status": "unavailable",
            "app": "ok",
            "database": "unavailable",
        }
        spec = public_client.get("/openapi.json").json()

    assert {
        (method, path)
        for path, operations in spec["paths"].items()
        for method in operations
    } == {
        ("get", "/info"),
        ("get", "/health"),
        ("post", "/auth/token"),
        ("post", "/auth/register"),
        ("post", "/experiments"),
        ("get", "/experiments"),
        ("get", "/experiments/{id}/metrics"),
        ("get", "/experiments/{id}/final"),
        ("get", "/models/compare"),
        ("post", "/forward"),
        ("get", "/history"),
        ("get", "/stats"),
        ("delete", "/history"),
    }
    for path in ("/info", "/health", "/auth/token", "/auth/register"):
        assert all(
            "security" not in operation for operation in spec["paths"][path].values()
        )
