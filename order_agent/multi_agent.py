"""Multi-agent drive-thru order taker (CMPSC 448 final project).

Same conversation agent as ollama_agent.py, plus three helper agents that each have one job:

  1. Customer-read agent  - before each reply, reads the customer's latest words and decides if they
                             are rushed, unsure, or normal. Rushed -> skip the extra questions;
                             unsure -> suggest one or two popular items.
  2. Validator agent      - before any add_item / update_item runs, checks it against what the customer
                             actually said (catches items the customer never agreed to, wrong
                             quantities, made-up proteins/sizes). A rejected call is sent back to the
                             conversation agent as an error so it asks the customer instead.
  3. Critic agent         - when the customer finishes (get_order_summary), compares the whole
                             transcript with the order and lists mismatches for the conversation agent
                             to fix before the read-back.

The single-agent OllamaAgent is the baseline. Turn helpers on or off with MULTI_AGENTS
(default "reader,validator,critic"), e.g. MULTI_AGENTS=validator,critic for an ablation run.

Every helper call is logged ("agent" events) and counted in self.stats so the eval can report how
often each agent stepped in and how much time it added.
"""

from __future__ import annotations

import json
import os
import time
from typing import Iterator

from .ollama_agent import MODEL, OllamaAgent

ALL_AGENTS = ("reader", "validator", "critic")
HELPER_MODEL = os.environ.get("HELPER_MODEL", MODEL)  # same model by default; a smaller one is faster
MAX_CRITIC_RUNS = 2  # per conversation, so the critic can't loop forever
NUM_CTX = 16384  # same as the conversation agent in ollama_agent.py (see _ask)


# JSON schemas the helper answers must follow. Ollama enforces them while the model writes (structured
# outputs), so a helper can't skip a field. The critic must write customer_wants before problems.
READER_SCHEMA = {"type": "object", "required": ["mood", "why"], "properties": {
    "mood": {"type": "string", "enum": ["rushed", "unsure", "normal"]}, "why": {"type": "string"}}}
VALIDATOR_SCHEMA = {"type": "object", "required": ["reason", "approve", "ask"], "properties": {
    "reason": {"type": "string"}, "approve": {"type": "boolean"}, "ask": {"type": "string"}}}
CRITIC_SCHEMA = {"type": "object", "required": ["customer_wants", "problems"], "properties": {
    "customer_wants": {"type": "array", "items": {"type": "string"}},
    "problems": {"type": "array", "items": {"type": "object", "required": ["problem"], "properties": {
        "line_number": {"type": "integer"}, "problem": {"type": "string"}}}}}}

READER_PROMPT = """\
You read drive-thru customers. Given the recent conversation and the customer's latest words, \
decide how the customer is acting right now:
- "rushed": clearly in a hurry: says so ("I'm in a hurry", "in a rush", "make it quick"), or sounds \
impatient or annoyed with the questions. Note: "that's it", "that's all", "no thanks" or a short answer \
on its own is just a normal way to finish or decline, NOT rushed.
- "unsure": um/uh with no clear item, "I don't know", "what's good?", asks for ideas, hesitant.
- "normal": anything else (ordering clearly at a normal pace).
Answer with JSON only: {"mood": "rushed" | "unsure" | "normal", "why": "<a few words>"}"""

VALIDATOR_PROMPT = """\
You check a drive-thru ordering assistant's work before it changes the order. You get the recent \
conversation, the current order, and ONE proposed change (add_item or update_item).

Approve it if the customer asked for it anywhere in the conversation and didn't cancel it later. \
Customers often name several items in one sentence and the assistant handles them one at a time, so \
the item may have been asked for several turns ago. Speech-to-text is messy, so misspellings, nicknames and \
aliases count as asking ("crunch rap" = Crunchwrap Supreme, "baja" = Baja Blast, "DLT" = Doritos \
Locos Taco). A drink with no size said is fine (it defaults to medium). Items that come with \
standard ingredients are fine without the customer listing them.

Substitutes and guesses need an explicit yes. If the item is not what the customer actually named \
(a suggestion, a replacement for something not on the menu, or a guess at what an unclear word meant, \
e.g. "chicken sandwich" -> Chicken Quesadilla), approve it ONLY if the customer clearly said yes to \
that exact item ("yes", "sure", "yeah the quesadilla"). "No thanks", "that's it", "that's all", \
silence, or ordering something else is NOT a yes.

Reject it ONLY if you are confident it is wrong, for example:
- the item is a substitute, suggestion, or guess the customer never clearly said yes to;
- the item is something the customer asked to remove or cancel;
- the quantity, size, protein, style, or ingredient changes don't match what the customer said;
- the customer was only repeating or confirming an item already on the order (adding it would \
duplicate it).

Answer with JSON only:
{"reason": "<short reason>", "approve": true | false, "ask": "<if rejected: the question the \
assistant should ask the customer, else empty>"}"""

CRITIC_PROMPT = """\
You check a finished drive-thru order before it is read back to the customer. Work in two steps.

Step 1: read ONLY the customer's lines and list every item the customer wants in the end, with \
quantity and details (size, protein, changes). Customers often name several things in one sentence: \
list each one. Later words override earlier ones (a change or cancel wins). Leave out things the \
assistant said aren't on the menu, and suggestions the customer didn't clearly say yes to.

Step 2: compare your list with the order lines. A problem is: an item from your list missing from the \
order, an order line that is not on your list (the customer never asked for it or agreed to it), or a \
wrong quantity, size, protein, style, combo drink, or ingredient change. Don't flag drink sizes left at \
the default medium, standard ingredients, or the order of the lines.

Answer with JSON only:
{"customer_wants": ["<item 1 with details>", "..."],
 "problems": [{"line_number": <int or null>, "problem": "<what is wrong and what it should be>"}]}
"problems" is an empty list if the order matches."""


def _enabled_agents(agents: str | None) -> set[str]:
    raw = agents if agents is not None else os.environ.get("MULTI_AGENTS", ",".join(ALL_AGENTS))
    names = {a.strip().lower() for a in raw.split(",") if a.strip()}
    unknown = names - set(ALL_AGENTS)
    if unknown:
        raise ValueError(f"Unknown agents {sorted(unknown)}. Choose from {', '.join(ALL_AGENTS)}.")
    return names


class MultiAgent(OllamaAgent):
    def __init__(self, agents: str | None = None, helper_model: str = HELPER_MODEL, **kwargs):
        super().__init__(**kwargs)
        self.agents = _enabled_agents(agents)
        self.helper_model = helper_model
        self.mood = "normal"
        self.critic_runs = 0
        self.stats = {
            "reader_calls": 0, "rushed_turns": 0, "unsure_turns": 0,
            "validator_calls": 0, "validator_rejections": 0,
            "critic_calls": 0, "critic_flags": 0,
            "helper_errors": 0, "helper_seconds": 0.0,
        }

    # ------------------------------------------------------------------ helpers
    def _transcript(self, last: int | None = None) -> str:
        """The conversation so far as plain lines (customer and assistant only)."""
        lines = []
        for e in self.log.events:
            if e["type"] == "customer":
                lines.append(f"Customer: {e['text']}")
            elif e["type"] == "ai" and e.get("text"):
                lines.append(f"Assistant: {e['text']}")
        return "\n".join(lines[-last:] if last else lines) or "(nothing yet)"

    def _order_text(self) -> str:
        if not self.order.lines:
            return "(empty)"
        return "\n".join(f"line {i + 1}: {l.describe()}" for i, l in enumerate(self.order.lines))

    def _ask(self, role: str, system: str, user: str, schema: dict | None = None) -> dict:
        """One helper-agent call. Returns its JSON answer, or {} if the call or the JSON failed
        (a failed helper never blocks the order: callers treat {} as 'no objection')."""
        t0 = time.perf_counter()
        answer: dict = {}
        for attempt in range(2):  # one retry if Ollama drops the connection
            try:
                resp = self.client.chat(
                    model=self.helper_model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    format=schema or "json",
                    think=False,
                    keep_alive="30m",
                    # Must match the conversation agent's num_ctx (ollama_agent.py). A different context size
                    # makes Ollama unload and reload the whole model on every switch between agents.
                    options={"num_ctx": NUM_CTX, "temperature": 0},
                )
                answer = json.loads(resp.message.content or "{}")
                if not isinstance(answer, dict):
                    answer = {}
                break
            except ValueError as e:  # the model wrote bad JSON: no point retrying
                self.stats["helper_errors"] += 1
                answer = {"_error": f"bad JSON: {e}"[:200]}
                break
            except Exception as e:  # connection or model problems
                if attempt == 0:
                    time.sleep(1)
                    continue
                self.stats["helper_errors"] += 1
                answer = {"_error": str(e)[:200]}
        seconds = time.perf_counter() - t0
        self.stats["helper_seconds"] = round(self.stats["helper_seconds"] + seconds, 3)
        self.log.add("agent", role=role, seconds=round(seconds, 3), answer=answer)
        return {} if "_error" in answer else answer

    # ------------------------------------------------------------ 1. customer-read agent
    def _read_customer(self, customer_text: str) -> str | None:
        """Classify the customer's mood; return a note for the conversation agent, or None."""
        self.stats["reader_calls"] += 1
        answer = self._ask("reader", READER_PROMPT, schema=READER_SCHEMA, user=
                           f"Recent conversation:\n{self._transcript(last=6)}\n\n"
                           f"Customer's latest words: {customer_text}")
        mood = str(answer.get("mood", "normal")).lower()
        if mood not in ("rushed", "unsure", "normal"):
            mood = "normal"
        if mood == "rushed":
            self.stats["rushed_turns"] += 1
            self.mood = "rushed"  # sticky: once rushed, stay quick for the rest of the order
            self.order.skip_extras = True
            return ("The customer is in a rush. Keep it moving: don't suggest anything, and when they're done "
                    "call get_order_summary with customer_in_a_rush=true. Still ask anything the order truly "
                    "needs, like a protein or a combo drink.")
        if mood == "unsure":
            self.stats["unsure_turns"] += 1
            if self.mood != "rushed":
                self.mood = "unsure"
            return ("The customer seems unsure. Suggest one or two popular items (like the Crunchwrap Supreme "
                    "or a Baja Blast) once, as a question. Don't add anything until they say yes.")
        return None

    def _respond(self, customer_text: str) -> Iterator[str]:
        note = self._read_customer(customer_text) if "reader" in self.agents else None
        text = f"{customer_text}\n\n[Note from the customer-read agent: {note}]" if note else customer_text
        yield from super()._respond(text)

    # ------------------------------------------------------------ 2 + 3. validator and critic
    def _run_tool(self, name: str, args: dict) -> tuple[str, bool]:
        if name in ("add_item", "update_item") and "validator" in self.agents and isinstance(args, dict):
            rejected = self._validate(name, args)
            if rejected:
                return rejected, True
        output, is_error = super()._run_tool(name, args)
        if name == "get_order_summary" and not is_error and "critic" in self.agents:
            output = self._critique(output)
        return output, is_error

    def _validate(self, name: str, args: dict) -> str | None:
        """Return an error message if the validator rejects the call, else None."""
        self.stats["validator_calls"] += 1
        answer = self._ask("validator", VALIDATOR_PROMPT, schema=VALIDATOR_SCHEMA, user=
                           f"Recent conversation:\n{self._transcript(last=8)}\n\n"
                           f"Current order:\n{self._order_text()}\n\n"
                           f"Proposed change: {name}({json.dumps(args)})")
        if answer.get("approve", True) is False:
            self.stats["validator_rejections"] += 1
            reason = str(answer.get("reason", "")).strip() or "this doesn't match what the customer said"
            ask = str(answer.get("ask", "")).strip()
            return (f"Not done. The order checker says: {reason}. "
                    + (f"Ask the customer: {ask}" if ask else "Ask the customer instead of guessing."))
        return None

    def _critique(self, output: str) -> str:
        """Run the critic on a finished order; add any problems to the get_order_summary result."""
        # Runs on an empty order too: "nothing was added" is exactly when an item may have been forgotten.
        if self.critic_runs >= MAX_CRITIC_RUNS:
            return output
        self.critic_runs += 1
        self.stats["critic_calls"] += 1
        answer = self._ask("critic", CRITIC_PROMPT, schema=CRITIC_SCHEMA, user=
                           f"Full conversation:\n{self._transcript()}\n\nOrder lines:\n{self._order_text()}")
        problems = [p for p in answer.get("problems", []) if isinstance(p, dict) and p.get("problem")]
        if not problems:
            return output
        self.stats["critic_flags"] += len(problems)
        try:
            result = json.loads(output)
        except ValueError:
            result = {"summary": output}
        result["order_checker_issues"] = problems
        result["next_step"] = ("Before anything else, fix these problems with add_item / update_item / remove_item "
                               "(ask the customer only if it's unclear what they want), then call "
                               "get_order_summary again: "
                               + "; ".join(str(p["problem"]) for p in problems))
        return json.dumps(result)
