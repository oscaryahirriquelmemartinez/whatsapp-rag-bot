from pydantic import BaseModel, ConfigDict, Field

from src.schemas.chat import RAGDecision


class LLMUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    fallback_used: bool = False


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: RAGDecision
    usage: LLMUsage | None = None
    chunks_used: int = 0
    guardrail: str | None = None
    route: str | None = None
    tool_steps: int = 0
    tool_outcomes: list[str] = Field(default_factory=list)
    retrieval_degraded: bool = False
    schema_errors: int = 0
    timings_ms: dict[str, float] = Field(default_factory=dict)
