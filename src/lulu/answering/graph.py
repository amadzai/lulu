"""The answering graph: guard_input, choose_context, stuff or retrieve, generate."""

from typing import Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from ..knowledge.notes import Note
from ..knowledge.search_index import SearchIndex
from ..settings import ContextMode, Settings
from .prompt import answer_message, classifier_prompt, format_chunks, format_knowledge_base
from .unknown import parse_reply

GENERATE = "generate"

ReplyKind = Literal["answered", "unknown", "declined"]
GuardLabel = Literal["on_topic", "off_topic", "injection"]


class EmptyReply(Exception):
    """The model ended its answer without any text for the Visitor."""

    def __init__(self, reply: AIMessage) -> None:
        tokens = reply.usage_metadata["output_tokens"] if reply.usage_metadata else "unknown"
        reason = reply.response_metadata.get("finish_reason", "unknown")
        super().__init__(f"no text after {tokens} output tokens, stop reason: {reason}")


class GuardVerdict(BaseModel):
    """The input guard classifier's structured output."""

    label: GuardLabel


DECLINED_LABELS: frozenset[GuardLabel] = frozenset({"off_topic", "injection"})


class AnswerState(TypedDict):
    turns: list[BaseMessage]
    guard_label: GuardLabel
    context_mode: ContextMode
    context: str
    answer: str
    is_unknown: bool


def is_declined(state: AnswerState | dict) -> bool:
    """Whether the input guard ended the graph with the fixed decline result."""
    return state.get("guard_label") in DECLINED_LABELS


def reply_kind(final_state: dict) -> ReplyKind:
    """How a graph that ran to its end replied."""
    if is_declined(final_state):
        return "declined"
    return "unknown" if final_state["is_unknown"] else "answered"


def build_graph(
    settings: Settings,
    notes: tuple[Note, ...],
    search_index: SearchIndex | None,  # None means Stuffing
    chat_model: BaseChatModel,
) -> CompiledStateGraph:
    # Built once per Instance so the Stuffed context is the same bytes on every request.
    knowledge_base = format_knowledge_base(notes)
    classifier = chat_model.with_structured_output(GuardVerdict)

    async def guard_input(state: AnswerState) -> dict:
        messages = [SystemMessage(classifier_prompt(settings)), *state["turns"]]
        verdict = GuardVerdict.model_validate(
            await classifier.ainvoke(messages)
        )  # some providers return a dict
        return {"guard_label": verdict.label}

    def route_by_guard(state: AnswerState) -> str:
        return END if is_declined(state) else "choose_context"

    def choose_context(state: AnswerState) -> dict:
        return {"context_mode": "stuff" if search_index is None else "rag"}

    def route_by_context_mode(state: AnswerState) -> ContextMode:
        return state["context_mode"]

    def stuff(state: AnswerState) -> dict:
        return {"context": knowledge_base}

    def retrieve(state: AnswerState) -> dict:
        assert search_index
        chunks = search_index.search(state["turns"][-1].text, settings.retrieval_k)
        return {"context": format_chunks(chunks)}

    async def generate(state: AnswerState) -> dict:
        system = answer_message(settings, state["context_mode"], state["context"])
        reply = await chat_model.ainvoke([system, *state["turns"]])
        answer, is_unknown = parse_reply(reply.text)
        if not answer and not is_unknown:
            raise EmptyReply(reply)
        return {"answer": answer, "is_unknown": is_unknown}

    graph = StateGraph(AnswerState)
    graph.add_node("guard_input", guard_input)
    graph.add_node("choose_context", choose_context)
    graph.add_node("stuff", stuff)
    graph.add_node("retrieve", retrieve)
    graph.add_node(GENERATE, generate)
    graph.add_edge(START, "guard_input")
    graph.add_conditional_edges("guard_input", route_by_guard, ["choose_context", END])
    graph.add_conditional_edges(
        "choose_context", route_by_context_mode, {"stuff": "stuff", "rag": "retrieve"}
    )
    graph.add_edge("stuff", GENERATE)
    graph.add_edge("retrieve", GENERATE)
    graph.add_edge(GENERATE, END)
    return graph.compile()
