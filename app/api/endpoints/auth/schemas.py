"""Public authentication and registration schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(
        min_length=3, max_length=50, pattern=r"^[^\s\x00-\x1f\x7f]+$"
    )
    password: str = Field(min_length=8, max_length=128, repr=False)


class RegisterResponse(BaseModel):
    id: str
    username: str
