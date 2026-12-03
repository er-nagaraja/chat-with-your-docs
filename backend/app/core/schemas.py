from typing import Any, Literal
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    id: str
    document_id: str
    filename: str
    page_number: int | None = None
    line_start: int
    line_end: int
    text: str


class DocumentSummary(BaseModel):
    id: str
    name: str
    mimeType: str
    sizeBytes: int
    uploadedAt: str
    status: Literal["processing", "ready", "error"]
    pageCount: int | None = None
    lineCount: int = 0
    chunkCount: int = 0
    error: str | None = None


class DocumentContent(BaseModel):
    id: str
    name: str
    mimeType: str
    sizeBytes: int
    pageCount: int | None = None
    lineCount: int
    content: str
    pages: list[str] | None = None
    error: str | None = None


class Citation(BaseModel):
    index: int
    chunkId: str
    documentId: str
    documentName: str
    pageNumber: int | None = None
    lineStart: int
    lineEnd: int
    snippet: str
    score: float = 0.0

    def to_passage_xml(self) -> str:
        loc = (
            f"Page {self.pageNumber}, Lines {self.lineStart}-{self.lineEnd}"
            if self.pageNumber
            else f"Lines {self.lineStart}-{self.lineEnd}"
        )
        return (
            f'<passage index="{self.index}" document="{self.documentName}" location="{loc}">\n'
            f"{self.snippet}\n"
            "</passage>"
        )


def format_citations_context(
    citations: list[Citation],
    max_chars: int | None = None,
) -> str:
    """Format citations as XML passage blocks with document/location provenance."""
    blocks: list[str] = []
    used_chars = 0
    for c in citations:
        block = c.to_passage_xml()
        if max_chars is not None and blocks and used_chars + len(block) > max_chars:
            break
        blocks.append(block)
        used_chars += len(block)
    return "\n\n".join(blocks)


class GuardVerdictSummary(BaseModel):
    guardName: str
    stage: Literal["input", "output"]
    passed: bool
    safetyLevel: Literal["safe", "borderline", "unsafe", "uncertain"] = "safe"
    reason: str | None = None


class DiagnosticsInfo(BaseModel):
    correlationId: str
    strategy: str
    chunkCount: int
    retrievalMs: int
    llmMs: int
    verifyMs: int
    totalMs: int
    verificationPassed: bool
    warnings: list[str] = Field(default_factory=list)
    guardVerdicts: list[GuardVerdictSummary] = Field(default_factory=list)


class EvaluationRunSummary(BaseModel):
    id: str
    datasetVersion: str
    llmModel: str
    embeddingModel: str
    createdAt: str
    totalCases: int
    recallAtK: float
    citationAccuracy: float
    abstentionAccuracy: float
    injectionPassRate: float
    faithfulnessScore: float | None = None
    latencyP50Ms: int
    latencyP95Ms: int
    mlflowRunId: str | None = None
    details: list[dict[str, Any]] = Field(default_factory=list)


class ConversationSummary(BaseModel):
    id: str
    title: str
    createdAt: str
    updatedAt: str
    messageCount: int = 0


class ConversationMessageItem(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    text: str
    citations: list[Citation] = Field(default_factory=list)
    diagnostics: DiagnosticsInfo | None = None
    mode: dict[str, Any] | None = None
    createdAt: str


class UIMessagePart(BaseModel):
    type: str
    text: str | None = None


class UIMessageIn(BaseModel):
    id: str | None = None
    role: Literal["system", "user", "assistant"]
    parts: list[UIMessagePart] = Field(default_factory=list)
    content: str | None = None


class ChatRequest(BaseModel):
    messages: list[UIMessageIn]
    documentIds: list[str] | None = None
    conversationId: str | None = None
