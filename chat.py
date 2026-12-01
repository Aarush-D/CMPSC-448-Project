"""Phase 1: talk to the ordering agent by typing.

Run:  .venv/bin/python chat.py
Type 'quit' to leave, 'order' to peek at the current order.
"""

import json
import time

from dotenv import load_dotenv

load_dotenv()  # reads settings (ORDER_AGENT_PROVIDER, OLLAMA_MODEL, ...) from .env if present

from order_agent.agent import make_agent  # noqa: E402


def speak(chunks) -> None:
    start = time.perf_counter()
    first = None
    print("AI: ", end="", flush=True)
    for chunk in chunks:
        if first is None:
            first = time.perf_counter() - start
        print(chunk, end="", flush=True)
    print(f"   [{first or 0:.2f}s to first word]" if first else "")


def main() -> None:
    agent = make_agent(source="chat")
    print(f"Using {type(agent).__name__} ({getattr(agent, 'model', '')})\n")
    speak(agent.greet())
    try:
        converse(agent)
    finally:
        path = agent.save_conversation()
        if path:
            print(f"Conversation saved to {path.relative_to(path.parents[2])}")


def converse(agent) -> None:
    while not agent.order.submitted:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text.lower() == "quit":
            return
        if text.lower() == "order":
            print(json.dumps(agent.order.summary(), indent=2))
            continue
        speak(agent.respond(text))
    print(f"\nOrder saved to orders/{agent.order.submitted['order_id']}.json")


if __name__ == "__main__":
    main()
