"""Scripted chat model so the agent graph can be tested without any API."""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedToolModel(BaseChatModel):
    """Turn 1: call `tool_name` with the user's question. Turn 2: give `final_text`."""

    tool_name: str
    final_text: str = "final answer"

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if any(isinstance(m, ToolMessage) for m in messages):
            message = AIMessage(content=self.final_text)
        else:
            message = AIMessage(
                content="",
                tool_calls=[
                    {"name": self.tool_name, "args": {"query": messages[-1].content}, "id": "call_1", "type": "tool_call"}
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=message)])


class AlwaysFailingModel(BaseChatModel):
    """Raises on every call - lets us test Ragas wiring without an API."""

    @property
    def _llm_type(self) -> str:
        return "always-failing"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("offline test model: no LLM available")
