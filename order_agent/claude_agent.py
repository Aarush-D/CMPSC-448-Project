"""Cloud brain: Claude via the Anthropic API. Set ORDER_AGENT_PROVIDER=claude to use it."""

from __future__ import annotations

import os
from typing import Iterator

import anthropic

from .agent import FALLBACK_LINE, TOOLS, BaseAgent

MODEL = os.environ.get("ORDER_AGENT_MODEL", "claude-opus-5-5")
# Lower effort = faster replies. Ordering chat is simple, so "low" keeps latency down.
EFFORT = os.environ.get("ORDER_AGENT_EFFORT", "low")

# Stream tool inputs as they're generated (they're validated by Order before running).
CLAUDE_TOOLS = [{**t, "eager_input_streaming": True} for t in TOOLS]


class ClaudeAgent(BaseAgent):
    def __init__(self, client: anthropic.Anthropic | None = None, **kwargs):
        super().__init__(**kwargs)
        self.client = client or anthropic.Anthropic()
        self.messages: list[dict] = []

    def _respond(self, customer_text: str) -> Iterator[str]:
        """Send what the customer said; yield the reply as it streams."""
        self.messages.append({"role": "user", "content": customer_text})
        retries = 0
        while True:
            try:
                with self.client.beta.messages.stream(
                    model=MODEL,
                    max_tokens=4096,  # replies are a sentence or two; this is just a safety cap
                    system=self.system,
                    tools=CLAUDE_TOOLS,
                    messages=self.messages,
                    output_config={"effort": EFFORT},
                    cache_control={"type": "ephemeral"},  # cache the big menu prompt between turns
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                ) as stream:
                    for event in stream:
                        if event.type == "text":
                            yield event.text
                    response = stream.get_final_message()
            except ValueError:
                # A tool input arrived as unparseable JSON; ask again (bounded).
                retries += 1
                if retries > 2:
                    yield FALLBACK_LINE
                    self.messages.append({"role": "assistant", "content": FALLBACK_LINE})
                    return
                continue

            if response.stop_reason == "refusal":
                yield FALLBACK_LINE
                self.messages.append({"role": "assistant", "content": FALLBACK_LINE})
                return

            has_tool_call = any(b.type == "tool_use" for b in response.content)
            if response.stop_reason == "max_tokens" and has_tool_call:
                # A cut-off tool call can't be run safely; don't keep it in history.
                yield FALLBACK_LINE
                self.messages.append({"role": "assistant", "content": FALLBACK_LINE})
                return

            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason != "tool_use":
                return  # end_turn (or max_tokens): the reply is done

            results = []
            for block in response.content:
                if block.type == "tool_use":
                    output, is_error = self.run_tool(block.name, block.input)
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": output, "is_error": is_error})
            self.messages.append({"role": "user", "content": results})
