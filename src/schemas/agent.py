from pydantic import BaseModel, ConfigDict, Field

from src.schemas.chat import RAGDecision


class LLMUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    fallback_used: bool = False
    fallback_hops: int = Field(default=0, ge=0)  # eslabones fallidos antes del que respondió
    # Metadatos opcionales del proveedor (compatibles con los constructores existentes).
    provider: str = "unknown"
    latency_ms: float | None = Field(default=None, ge=0)
    ttft_ms: float | None = Field(default=None, ge=0)  # None: sin streaming

    @property
    def estimated_cost_usd(self) -> float:
        return self.cost_usd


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
