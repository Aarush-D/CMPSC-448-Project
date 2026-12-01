"""Local brain: any Ollama model with tool calling (default: Gemma 4 26B-A4B)."""

from __future__ import annotations

import os
from typing import Iterator

import ollama

from .agent import FALLBACK_LINE, TOOLS, AckStripper, BaseAgent, SpeechFilter

MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:26b-a4b-it-qat")
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MAX_TOOL_ROUNDS = 6  # stop a confused model from looping on tool calls forever

OLLAMA_TOOLS = [
    {"type": "function",
     "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
    for t in TOOLS
]


class OllamaAgent(BaseAgent):
    def __init__(self, client: ollama.Client | None = None, model: str = MODEL, **kwargs):
        super().__init__(**kwargs)
        self.client = client or ollama.Client(host=HOST)
        self.model = model
        self.messages: list[dict] = [{"role": "system", "content": self.system}]

    def _respond(self, customer_text: str) -> Iterator[str]:
        """Send what the customer said; yield the reply as it streams (so speech can start early)."""
        self.messages.append({"role": "user", "content": customer_text})
        ack = None  # quick "Got it." said while the order updates
        for _ in range(MAX_TOOL_ROUNDS):
            content, tool_calls = "", []
            stripper = AckStripper() if ack else None
            speech = SpeechFilter()  # code or JSON the model writes is never spoken
            stream = self.client.chat(
                model=self.model,
                messages=self.messages,
                tools=OLLAMA_TOOLS,
                stream=True,
                think=False,  # thinking adds seconds of silence; ordering doesn't need it
                keep_alive="30m",  # keep the model loaded so the next reply starts fast
                options={"num_ctx": 16384},  # room for the menu prompt plus a long order
            )

            def say(piece: str) -> str:
                return stripper.feed(piece) if stripper and piece else piece

            for chunk in stream:
                msg = chunk.message
                if msg.content and (text := say(speech.feed(msg.content))):
                    content += text
                    yield text
                if msg.tool_calls:
                    tool_calls.extend((tc.function.name, dict(tc.function.arguments or {}))
                                      for tc in msg.tool_calls)
            if text := say(speech.flush()):
                content += text
                yield text
            if stripper and (text := stripper.flush()):
                content += text
                yield text
            written = [] if tool_calls else speech.tool_calls()  # calls the model wrote as text
            tool_calls.extend(written)

            if not tool_calls:
                if ack and not content.strip():
                    # The model had nothing to add after the quick "Got it." Don't leave the customer hanging.
                    content = ("Thank you! Please pull forward to the window." if self.order.submitted
                               else "Anything else for you?")
                    yield content
                elif not content.strip():
                    content = FALLBACK_LINE  # it only wrote code we couldn't use
                    yield content
                # Record what was actually said, including the quick acknowledgement.
                said = f"{ack} {content}".strip() if ack else content
                self.messages.append({"role": "assistant", "content": said})
                return
            # (Gemma's chat template breaks if a tool-call message has text, so the ack is recorded at the end.)
            self.messages.append({"role": "assistant", "content": "" if written else content,
                                  "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in tool_calls]})
            any_ok, all_ok = False, True
            for name, args in tool_calls:  # these are instant (no model involved)
                output, is_error = self.run_tool(name, args)
                any_ok = any_ok or not is_error
                all_ok = all_ok and not is_error
                self.messages.append({"role": "tool", "tool_name": name,
                                      "content": f"ERROR: {output}" if is_error else output})
            if written and content.strip() and all_ok:
                # The model already told the customer what it did (around the code it wrote); that's the reply.
                said = f"{ack} {content}".strip() if ack else content
                self.messages.append({"role": "assistant", "content": said.strip()})
                return
            # A quick "Got it." while the model writes the reply, but not when nothing worked
            # (then the reply is a question, like "Beef, chicken, or steak?").
            if any_ok and not content.strip() and ack is None:
                ack = self.next_ack()
                yield ack
                yield " "
            if content and not content.endswith((" ", "\n")):
                yield " "  # keep words apart if the model talks both before and after a tool call

        yield FALLBACK_LINE
        self.messages.append({"role": "assistant", "content": FALLBACK_LINE})
