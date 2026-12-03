import time
from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from app.core.config import settings
from app.core.schemas import Citation
from app.prompts.registry import render_assistant_prompt
from app.retrieval.hybrid import HybridRetriever


class RagState(TypedDict):
    session_id: str
    question: str
    retrieval_query: str
    document_ids: list[str] | None
    citations: list[Citation]
    strategy: str
    retrieval_ms: int
    sufficient: bool
    system_prompt: str
    fallback_answer: str


def build_assistant_system_prompt(
    citations: list[Citation],
    max_evidence_chars: int | None = None,
) -> str:
    """Format retrieved passages into XML evidence blocks within a character budget."""
    budget = (
        settings.max_evidence_chars
        if max_evidence_chars is None
        else max(1, max_evidence_chars)
    )
    evidence_blocks: list[str] = []
    used_chars = 0
    for c in citations:
        loc = (
            f"Page {c.pageNumber}, Lines {c.lineStart}-{c.lineEnd}"
            if c.pageNumber
            else f"Lines {c.lineStart}-{c.lineEnd}"
        )
        block = (
            f'<passage index="{c.index}" document="{c.documentName}" location="{loc}">\n'
            f"{c.snippet}\n"
            "</passage>"
        )
        if evidence_blocks and used_chars + len(block) > budget:
            break
        evidence_blocks.append(block)
        used_chars += len(block)

    evidence = "\n\n".join(evidence_blocks)
    return render_assistant_prompt(evidence)


def build_insufficient_evidence_message(question: str, has_scoped_docs: bool) -> str:
    if not has_scoped_docs:
        return (
            "No ready documents are currently selected in your session.\n\n"
            "Upload a PDF, TXT, MD, CSV, or JSON file in the Documents panel and ensure "
            "it is checked before asking a question."
        )
    return (
        f'I could not find supporting passages for "{question}" in the selected documents.\n\n'
        "Try selecting additional documents or asking about topics covered in your uploaded files."
    )


def create_rag_graph(retriever: HybridRetriever):
    def retrieve_node(state: RagState) -> dict:
        t0 = time.perf_counter()
        citations, strategy = retriever.retrieve(
            session_id=state["session_id"],
            query=state.get("retrieval_query") or state["question"],
            document_ids=state.get("document_ids"),
            top_k=5,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "citations": citations,
            "strategy": strategy,
            "retrieval_ms": elapsed_ms,
        }

    def prepare_node(state: RagState) -> dict:
        citations = state.get("citations", [])
        if not citations:
            return {
                "sufficient": False,
                "system_prompt": "",
                "fallback_answer": build_insufficient_evidence_message(
                    state["question"], has_scoped_docs=False
                ),
            }

        return {
            "sufficient": True,
            "system_prompt": build_assistant_system_prompt(citations),
            "fallback_answer": "",
        }

    graph = StateGraph(RagState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("prepare", prepare_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "prepare")
    graph.add_edge("prepare", END)
    return graph.compile()
