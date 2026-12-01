"""Shared agent pieces: the ordering tools and how they run.

The model-specific "brains" live in ollama_agent.py (local, default) and
claude_agent.py. Pick one with ORDER_AGENT_PROVIDER in .env.
"""

from __future__ import annotations

import itertools
import json
import os
import random
import re
from typing import Iterator

from .conversation_log import ConversationLog
from .menu import Menu
from .order import Order, OrderError
from .prompts import build_system_prompt

_CHANGE_SCHEMA = {
    "type": "array",
    "description": "Ingredient changes, e.g. [{action: 'no', ingredient: 'tomatoes'}]",
    "items": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["no", "easy", "extra", "add"]},
            "ingredient": {"type": "string"},
        },
        "required": ["action", "ingredient"],
        "additionalProperties": False,
    },
}

_ITEM_FIELDS = {
    "quantity": {"type": "integer", "minimum": 1, "maximum": 50},
    "size": {"type": "string", "description": "Fountain drinks only: small, medium, or large."},
    "protein": {"type": "string", "description": "Protein: beef, chicken, steak, beans, black_beans, potatoes. "
                                                 "Required for items marked ASK which protein."},
    "style": {"type": "string", "enum": ["fresco", "supreme", "vegetarian"]},
    "changes": _CHANGE_SCHEMA,
    "choice": {"type": "string",
               "description": "Power Menu Bowl protein (chicken/steak/veggie) or the drink for a combo/box."},
    "notes": {"type": "string", "description": "Anything else the kitchen should know."},
}

# Provider-neutral tool definitions (name, description, JSON schema).
TOOLS = [
    {
        "name": "add_item",
        "description": "Add one menu item (with any customizations) to the customer's order. quantity is how many "
                       "to add now: 'another soft taco' is quantity 1 (it joins the soft taco already ordered).",
        "input_schema": {
            "type": "object",
            "properties": {
                "item": {"type": "string", "description": "Menu item name or id, e.g. 'Crunchwrap Supreme'."},
                **_ITEM_FIELDS,
            },
            "required": ["item"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_item",
        "description": "Change an item already in the order. Only pass the fields that change. "
                       "Passing 'changes' replaces that line's ingredient changes entirely.",
        "input_schema": {
            "type": "object",
            "properties": {
                "line_number": {"type": "integer", "minimum": 1},
                **_ITEM_FIELDS,
                "only_count": {"type": "integer", "minimum": 1,
                               "description": "Apply the change to only this many of the line's items, e.g. "
                                              "'two crunchwraps, only one with no tomatoes' -> only_count 1. "
                                              "The rest stay as they were (the line is split in two)."},
            },
            "required": ["line_number"],
            "additionalProperties": False,
        },
    },
    {
        "name": "remove_item",
        "description": "Remove a line from the order.",
        "input_schema": {
            "type": "object",
            "properties": {"line_number": {"type": "integer", "minimum": 1}},
            "required": ["line_number"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_order_summary",
        "description": "Call when the customer says they're done ordering (or to check line numbers). "
                       "Returns the order, total, and next_step: the next part of the drive-thru script to do.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_in_a_rush": {
                    "type": "boolean",
                    "description": "True if the customer seems rushed or uninterested in extra questions; "
                                   "skips the round-up and sauce questions.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "answer_drink_offer",
        "description": "Record the customer's answer when you asked if they'd like to add a drink.",
        "input_schema": {
            "type": "object",
            "properties": {"wants_drink": {"type": "boolean"}},
            "required": ["wants_drink"],
            "additionalProperties": False,
        },
    },
    {
        "name": "set_round_up",
        "description": "Record whether the customer wants to round up their total for the Live Más Foundation.",
        "input_schema": {
            "type": "object",
            "properties": {"round_up": {"type": "boolean"}},
            "required": ["round_up"],
            "additionalProperties": False,
        },
    },
    {
        "name": "set_sauces",
        "description": "Set the free sauce packets for the order. Pass an empty list if they don't want any.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sauces": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "sauce": {"type": "string", "enum": ["mild", "hot", "fire", "diablo"]},
                            "quantity": {"type": "integer", "minimum": 1, "maximum": 20},
                        },
                        "required": ["sauce"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["sauces"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_order",
        "description": "Send the finished order to the kitchen. Only call after you read the order back and "
                       "the customer confirmed it. No name is needed: the kitchen screen shows an order number.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]
_TOOL_NAMES = {t["name"] for t in TOOLS}

class Ack(str):
    """A quick acknowledgement said the moment the order changes, while the model is still
    writing its real reply. The voice server plays these from a pre-made audio cache."""


ACKS = ["Got it.", "Okay.", "Sure.", "Alright.", "You got it."]

# The model's own reply usually opens with an acknowledgement too; drop it so we don't say it twice.
_LEADING_ACK = re.compile(
    r"^\s*(?:(?:got it|okay|ok|sure thing|sure|alright|all right|you got it|no problem|perfect|"
    r"great|awesome|absolutely|of course|sounds good)\b[,.!]*\s*)+(?:so,?\s+)?", re.I)


def strip_leading_ack(text: str) -> str:
    rest = _LEADING_ACK.sub("", text, count=1)
    return rest[:1].upper() + rest[1:] if rest != text else text


class AckStripper:
    """Streams text through, holding back just the opening words until it can tell whether
    they are a repeat acknowledgement to drop."""

    HOLD = 30  # characters (~100 ms of model output, while the quick acknowledgement is playing)

    def __init__(self):
        self.buf, self.done = "", False

    def feed(self, text: str) -> str:
        if self.done:
            return text
        self.buf += text
        if len(self.buf) < self.HOLD:
            return ""
        return self.flush()

    def flush(self) -> str:
        if self.done:
            return ""
        self.done = True
        out, self.buf = strip_leading_ack(self.buf), ""
        return out


class SpeechFilter:
    """Keeps code out of speech. Now and then the model writes a tool call as text (a ```json block
    or a bare {...}) instead of really calling the tool. This holds such blocks back so they are
    never spoken, and keeps them so the agent can run the call the model meant to make."""

    def __init__(self):
        self.pending = ""      # text not yet safe to speak (may be the start of ```)
        self.block = None      # text of the block being captured, or None
        self.kind = ""         # "fence" (```...```) or "brace" ({...})
        self.depth = 0
        self.blocks: list[str] = []

    def feed(self, text: str) -> str:
        out = []
        self.pending += text
        while self.pending:
            if self.block is None:
                i = min((p for p in (self.pending.find("```"), self.pending.find("{")) if p >= 0), default=-1)
                if i < 0:
                    # hold back trailing backticks: they may be the start of ```
                    keep = len(self.pending) - len(self.pending.rstrip("`"))
                    out.append(self.pending[:len(self.pending) - keep])
                    self.pending = self.pending[len(self.pending) - keep:]
                    break
                out.append(self.pending[:i])
                if self.pending.startswith("```", i):
                    self.kind, self.pending = "fence", self.pending[i + 3:]
                else:
                    self.kind, self.depth, self.pending = "brace", 0, self.pending[i:]
                self.block = ""
            elif self.kind == "fence":
                j = self.pending.find("```")
                if j < 0:
                    keep = len(self.pending) - len(self.pending.rstrip("`"))
                    self.block += self.pending[:len(self.pending) - keep]
                    self.pending = self.pending[len(self.pending) - keep:]
                    break
                self._close(self.block + self.pending[:j])
                self.pending = self.pending[j + 3:]
            else:  # brace: read until the braces balance
                for k, ch in enumerate(self.pending):
                    self.depth += (ch == "{") - (ch == "}")
                    if self.depth == 0:
                        self._close(self.block + self.pending[:k + 1])
                        self.pending = self.pending[k + 1:]
                        break
                else:
                    self.block += self.pending
                    self.pending = ""
        return "".join(out)

    def _close(self, block: str) -> None:
        self.blocks.append(block)
        self.block = None

    def flush(self) -> str:
        """End of the reply: an unfinished block is dropped (never spoken); stray backticks too."""
        if self.block is not None:
            self.blocks.append(self.block)
            self.block = None
        rest, self.pending = self.pending.strip("`"), ""
        return rest

    def tool_calls(self) -> list[tuple[str, dict]]:
        """The tool calls written out in the captured blocks, if any."""
        calls = []
        for block in self.blocks:
            calls.extend(_parse_written_calls(block))
        return calls


def _parse_written_calls(block: str) -> list[tuple[str, dict]]:
    text = re.sub(r"^\s*(json|tool_code|python|tool_call)?\s*", "", block, flags=re.I).strip()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if data is not None:
        items = data if isinstance(data, list) else [data]
        calls = []
        for d in items:
            if not isinstance(d, dict):
                continue
            if isinstance(d.get("function"), dict):  # {"function": {"name": ..., "arguments": ...}}
                d = d["function"]
            name = next((d[k] for k in ("action", "name", "tool", "function", "tool_name")
                         if isinstance(d.get(k), str)), None)
            args = next((d[k] for k in ("arguments", "parameters", "args", "input") if isinstance(d.get(k), dict)),
                        {k: v for k, v in d.items() if k not in ("action", "name", "tool", "function", "tool_name")})
            if name in _TOOL_NAMES:
                calls.append((name, args))
        return calls
    # Python style: add_item(item="nacho_fries", quantity=1)
    import ast
    calls = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _TOOL_NAMES:
            try:
                calls.append((node.func.id, {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}))
            except ValueError:
                pass
    return calls


FALLBACK_LINE = "Sorry, I didn't catch that. Could you say it one more time?"
GREETING_CUE = "[Customer pulled up to the speaker. Greet them.]"


class BaseAgent:
    """Holds the menu, the order and the prompt; subclasses talk to a model."""

    def __init__(self, menu: Menu | None = None, source: str = "voice"):
        self.menu = menu or Menu()
        self.log = ConversationLog(source)
        self.order = Order(self.menu)
        self.system = build_system_prompt(self.menu.as_prompt_text(), self.menu.meta["restaurant"])
        self._acks = itertools.cycle(ACKS)

    def next_ack(self) -> Ack:
        return Ack(next(self._acks))

    def run_tool(self, name: str, args: dict) -> tuple[str, bool]:
        """Run one tool call. Returns (json_result, is_error)."""
        output, is_error = self._run_tool(name, args)
        self.log.add("tool", name=name, args=args, error=is_error, result=output[:300])
        return output, is_error

    def _run_tool(self, name: str, args: dict) -> tuple[str, bool]:
        if name not in _TOOL_NAMES:
            return f"Unknown tool {name}", True
        if not isinstance(args, dict):
            return "Tool input must be an object.", True
        try:
            if name == "add_item":
                result = self.order.add_item(**args)
            elif name == "update_item":
                result = self.order.update_item(**args)
            elif name == "remove_item":
                result = self.order.remove_item(**args)
            elif name == "get_order_summary":
                result = self.order.checkout(**args)
            elif name == "answer_drink_offer":
                result = self.order.answer_drink_offer(**args)
            elif name == "set_round_up":
                result = self.order.set_round_up(**args)
            elif name == "set_sauces":
                result = self.order.set_sauces(**args)
            else:
                result = self.order.submit()
            return json.dumps(result), False
        except OrderError as e:
            return str(e), True
        except TypeError as e:  # wrong/missing arguments from a malformed tool call
            return f"Bad arguments for {name}: {e}", True

    def respond(self, customer_text: str) -> Iterator[str]:
        """Send what the customer said; yield the reply as it streams. Everything is logged."""
        self.log.add("customer", text=customer_text)
        said, finished = [], False
        try:
            for piece in self._respond(customer_text):
                said.append(str(piece))
                yield piece
            finished = True
        finally:
            self.log.add("ai", text="".join(said).strip(), finished=finished)

    def _respond(self, customer_text: str) -> Iterator[str]:
        raise NotImplementedError  # the model-specific part (ollama_agent.py / claude_agent.py)

    def save_conversation(self):
        """Write this conversation to conversations/ (see conversation_log.py)."""
        return self.log.save(self.order)

    def note_interrupted(self, spoken: str) -> None:
        """The customer talked over the reply: record only what they actually heard."""
        messages = getattr(self, "messages", None)
        if messages is None:
            return
        self.log.add("interrupted", heard=spoken)
        heard = f"{spoken} [cut off: the customer started talking]" if spoken else \
            "[The customer started talking before you said anything.]"
        if messages and messages[-1].get("role") == "assistant" and isinstance(messages[-1].get("content"), str) \
                and not messages[-1].get("tool_calls"):
            messages[-1]["content"] = heard
        else:
            messages.append({"role": "assistant", "content": heard})

    def greet(self) -> Iterator[str]:
        """Open the conversation with one of the scripted greetings (fixed wording, pre-made audio)."""
        line = random.choice(self.menu.greetings)
        messages = getattr(self, "messages", None)
        if messages is not None:
            messages.append({"role": "user", "content": GREETING_CUE})
            messages.append({"role": "assistant", "content": line})
        self.log.add("ai", text=line, finished=True, greeting=True)
        yield Ack(line)


def make_agent(provider: str | None = None, **kwargs) -> BaseAgent:
    provider = (provider or os.environ.get("ORDER_AGENT_PROVIDER", "ollama")).lower()
    if provider == "ollama":
        from .ollama_agent import OllamaAgent
        return OllamaAgent(**kwargs)
    if provider == "claude":
        from .claude_agent import ClaudeAgent
        return ClaudeAgent(**kwargs)
    if provider == "multi":  # CMPSC 448: conversation agent + reader, validator and critic agents
        from .multi_agent import MultiAgent
        return MultiAgent(**kwargs)
    raise ValueError(f"Unknown ORDER_AGENT_PROVIDER '{provider}'. Use 'ollama', 'multi' or 'claude'.")
