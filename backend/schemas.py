from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: Literal["user", "assistant", "system"] = "user"
    content: str = Field(default="", max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    lang: Literal["en", "ar"] = "en"
    top_k: int = Field(default=5, ge=1, le=12)
    history: List[ChatTurn] = Field(default_factory=list)


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    lang: Literal["en", "ar"] = "en"
    top_k: int = Field(default=5, ge=1, le=12)


class ReportRequest(BaseModel):
    inspection: Dict[str, Any]
    lang: Literal["en", "ar"] = "en"
    top_k: int = Field(default=5, ge=1, le=12)


class ChatResponse(BaseModel):
    answer: str
    lang: str
    backend: str
    is_llm: bool = False
    fallback_reason: Optional[str] = None
    citations: List[str] = Field(default_factory=list)
    retrieved_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    retrieval_backend: Optional[str] = None
    groundedness: Dict[str, Any] = Field(default_factory=dict)
    generation_time_s: float = 0.0


class RetrieveResponse(BaseModel):
    query: str
    lang: str
    backend: str
    dense_available: bool = False
    results: List[Dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None


class ReportResponse(BaseModel):
    report: Dict[str, Any]
    lang: str
    backend: str
    is_llm: bool = False
    fallback_reason: Optional[str] = None
    retrieved_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    retrieval_backend: Optional[str] = None
    aspects: List[str] = Field(default_factory=list)
    groundedness: Dict[str, Any] = Field(default_factory=dict)
    generation_time_s: float = 0.0
    generated_at: Optional[str] = None
