"""The answering graph: guard_input, choose_context, stuff or retrieve, generate."""

from typing import Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .knowledge import Note
from .prompt import format_knowledge_base, system_prompt
from .settings import Settings

GENERATE = "generate"


ContextMode = Literal["stuff", "retrieve"]


class AnswerState(TypedDict):
    turns: list[BaseMessage]
    context_mode: ContextMode
    context: str
    answer: str


def build_graph(
    settings: Settings, notes: tuple[Note, ...], chat_model: BaseChatModel
) -> CompiledStateGraph:
    # Built once per Instance so the Stuffed context is the same bytes on every request.
    knowledge_base = format_knowledge_base(notes)

    def guard_input(state: AnswerState) -> dict:
        return {}  # Input guards arrive with the guard ticket.

    def choose_context(state: AnswerState) -> dict:
        return {"context_mode": "stuff"}  # Retrieval and auto mode arrive in later tickets.

    def route_by_context_mode(state: AnswerState) -> ContextMode:
        return state["context_mode"]

    def stuff(state: AnswerState) -> dict:
        return {"context": knowledge_base}

    def retrieve(state: AnswerState) -> dict:
        raise NotImplementedError("Retrieval is not built yet")

    async def generate(state: AnswerState) -> dict:
        messages = [SystemMessage(system_prompt(settings, state["context"])), *state["turns"]]
        reply = await chat_model.ainvoke(messages)
        return {"answer": reply.text}

    graph = StateGraph(AnswerState)
    graph.add_node("guard_input", guard_input)
    graph.add_node("choose_context", choose_context)
    graph.add_node("stuff", stuff)
    graph.add_node("retrieve", retrieve)
    graph.add_node(GENERATE, generate)
    graph.add_edge(START, "guard_input")
    graph.add_edge("guard_input", "choose_context")
    graph.add_conditional_edges("choose_context", route_by_context_mode, ["stuff", "retrieve"])
    graph.add_edge("stuff", GENERATE)
    graph.add_edge("retrieve", GENERATE)
    graph.add_edge(GENERATE, END)
    return graph.compile()
