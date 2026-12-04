from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HistoryMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(max_length=8_000)


class RateLimitResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allowed: bool
    scope: Literal["user", "tenant"] | None = None
    limit: int
    remaining: int
    retry_after_seconds: int = 0
