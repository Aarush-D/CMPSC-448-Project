"""Run a scripted drive-thru conversation through the agent and print timings.

Usage: .venv/bin/python scripts/demo_order.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from order_agent.agent import make_agent  # noqa: E402

SCRIPT = [
    "yeah can i get a crunch wrap, uh, no tomatoes, and a large baja",
    "actually make that two crunchwraps",
    "just the first one no tomatoes, the second one normal",
    "and a power bowl",
    "steak",
    "that's it",
    "yep that's right, name's Jordan",
]


def turn(agent, text):
    t0 = time.perf_counter(); first = None; out = ""
    for chunk in (agent.greet() if text is None else agent.respond(text)):
        first = first or time.perf_counter() - t0
        out += chunk
    total = time.perf_counter() - t0
    print(f"AI:  {out.strip()}\n     [first word {first or 0:.2f}s, full reply {total:.2f}s]")


agent = make_agent()
print(f"Using {type(agent).__name__} ({getattr(agent, 'model', '')})\n")
turn(agent, None)
for line in SCRIPT:
    if agent.order.submitted:
        break
    print(f"You: {line}")
    turn(agent, line)
print("\nFinal order:", json.dumps(agent.order.submitted or agent.order.summary(), indent=2))
