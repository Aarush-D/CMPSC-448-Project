"""Look back at saved conversations: what's working, what isn't, and lessons for the AI.

    .venv/bin/python scripts/review_conversations.py            # report + suggested lessons
    .venv/bin/python scripts/review_conversations.py --apply    # also save the lessons for the AI
    .venv/bin/python scripts/review_conversations.py --days 1 --no-ai   # just today's numbers

Conversations are saved automatically by the voice server and chat.py (in conversations/).
Lessons go in data/lessons.md, which the AI reads when it starts (restart the voice server
after --apply). You can edit or delete lines in that file by hand at any time.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from order_agent.conversation_log import CONVERSATIONS_DIR  # noqa: E402
from order_agent.prompts import LESSONS_PATH, load_lessons  # noqa: E402

MAX_LESSONS = 12


def load_conversations(days: int, folder: Path = CONVERSATIONS_DIR) -> list[dict]:
    cutoff = time.strftime("%Y-%m-%d", time.localtime(time.time() - days * 86400))
    convs = []
    for path in sorted(folder.glob("*/*.json")):
        if path.parent.name < cutoff:
            continue
        try:
            convs.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            pass
    return convs


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "0"


def report(convs: list[dict]) -> None:
    n = len(convs)
    done = [c for c in convs if c["outcome"] == "submitted"]
    print(f"\nConversations: {n}   sent to kitchen: {pct(len(done), n)}   left without ordering: {n - len(done)}")
    if not n:
        return
    turns = [sum(e["type"] == "customer" for e in c["events"]) for c in convs]
    print(f"Customer turns: avg {statistics.mean(turns):.1f}")
    if done:
        print(f"Time per finished order: avg {statistics.mean(c['duration_s'] for c in done):.0f} s")
    print(f"Rushed customers: {pct(sum(bool(c['customer_in_a_rush']) for c in convs), n)}")

    offered = [c for c in convs if c["wants_drink"] is not None]
    print(f"Drink offers: {len(offered)}, accepted {pct(sum(bool(c['wants_drink']) for c in offered), len(offered))}")
    asked = [c for c in convs if c["round_up"] is not None]
    print(f"Round-up asks: {len(asked)}, said yes {pct(sum(bool(c['round_up']) for c in asked), len(asked))}")
    sauce = [c for c in convs if c["sauces"] is not None]
    print(f"Sauce asks: {len(sauce)}, wanted some {pct(sum(bool(c['sauces']) for c in sauce), len(sauce))}")

    events = [e for c in convs for e in c["events"]]
    stt = [e["stt_ms"] for e in events if e["type"] == "timing" and "stt_ms" in e]
    first = [e["first_audio_ms"] for e in events if e["type"] == "timing" and "first_audio_ms" in e]
    if stt:
        print(f"Speech-to-text: median {statistics.median(stt):.0f} ms")
    if first:
        slow = sum(f > 2000 for f in first)
        print(f"You stop -> AI talks: median {statistics.median(first):.0f} ms, over 2 s: {pct(slow, len(first))}")
    print(f"Times the customer talked over the AI: {sum(e['type'] == 'interrupted' for e in events)}")
    print(f"Background noise ignored: {sum(e['type'] == 'ignored_noise' for e in events)}")

    errors = [e for e in events if e["type"] == "tool" and e.get("error")]
    unknown = Counter(m.group(1).lower() for e in errors
                      if (m := re.match(r"'(.+?)' isn't on the menu", e["result"])))
    if unknown:
        print("\nThings customers asked for that didn't match the menu (maybe add them as aliases):")
        for name, count in unknown.most_common(10):
            print(f"  {count} x {name!r}")
    kinds = Counter(re.sub(r"'.*?'", "'…'", e["result"])[:90] for e in errors
                    if not re.match(r"'(.+?)' isn't on the menu", e["result"]))
    if kinds:
        print("\nMost common order-system errors:")
        for text, count in kinds.most_common(6):
            print(f"  {count} x {text}")

    left = [c for c in convs if c["outcome"] == "abandoned"]
    if left:
        print("\nLast thing the AI said before a customer left:")
        for c in left[-5:]:
            ai = [e["text"] for e in c["events"] if e["type"] == "ai" and e.get("text")]
            print(f"  {c['started_at']}: {ai[-1][:110] if ai else '(nothing)'}")


def transcript(c: dict) -> str:
    lines = [f"[{c['outcome']}, {'rushed' if c['customer_in_a_rush'] else 'not rushed'}]"]
    for e in c["events"]:
        if e["type"] == "customer":
            lines.append(f"Customer: {e['text']}")
        elif e["type"] == "ai" and e.get("text"):
            lines.append(f"AI: {e['text']}")
        elif e["type"] == "interrupted":
            lines.append("(customer talked over the AI)")
        elif e["type"] == "tool" and e.get("error"):
            lines.append(f"(order system error: {e['result'][:120]})")
    return "\n".join(lines)


def suggest_lessons(convs: list[dict], existing: str) -> list[str]:
    """Ask the local model to read recent conversations and write short, concrete lessons."""
    import ollama

    from order_agent.ollama_agent import HOST, MODEL

    sample = convs[-25:]  # the most recent ones, to fit in the model's context
    prompt = f"""You coach the AI that takes orders at a Taco Bell drive-thru. It follows a fixed script \
(greeting, take the order, ask protein for some items, offer a drink if none, Live Más round-up, sauces, \
read-back with total, send to kitchen) and adapts to rushed or unsure customers.

Read these recent conversations and write up to {MAX_LESSONS} short lessons that would make the AI \
better: smoother, more natural, fewer mistakes, fewer customers leaving. Each lesson is one plain \
sentence the AI can follow, concrete and based on something that actually happened below. Keep good \
existing lessons, drop ones that no longer apply, and don't repeat the script itself.

Existing lessons:
{existing or "(none yet)"}

Conversations:
""" + "\n\n".join(transcript(c) for c in sample) + """

Reply with JSON: {"lessons": ["...", "..."]}"""
    resp = ollama.Client(host=HOST).chat(
        model=MODEL, messages=[{"role": "user", "content": prompt}], format="json",
        think=False, options={"num_ctx": 16384, "temperature": 0.2})
    try:
        lessons = json.loads(resp.message.content).get("lessons", [])
    except ValueError:
        return []
    return [str(l).strip().lstrip("- ") for l in lessons if str(l).strip()][:MAX_LESSONS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=7, help="look at the last N days (default 7)")
    ap.add_argument("--no-ai", action="store_true", help="numbers only, no suggested lessons")
    ap.add_argument("--apply", action="store_true", help="save the suggested lessons to data/lessons.md")
    ap.add_argument("--folder", type=Path, default=CONVERSATIONS_DIR, help=argparse.SUPPRESS)
    args = ap.parse_args()

    convs = load_conversations(args.days, args.folder)
    report(convs)
    if args.no_ai or not convs:
        return
    print("\nReading the conversations for lessons (takes a little while) ...")
    lessons = suggest_lessons(convs, load_lessons())
    if not lessons:
        print("No lessons suggested.")
        return
    print("\nSuggested lessons:")
    for l in lessons:
        print(f"  - {l}")
    if args.apply:
        LESSONS_PATH.write_text(
            "# Lessons from past conversations\n\n"
            "The AI reads every line starting with '- ' when it starts up. Written by\n"
            f"scripts/review_conversations.py on {time.strftime('%Y-%m-%d %H:%M')}; edit or delete freely.\n\n"
            + "\n".join(f"- {l}" for l in lessons) + "\n")
        print(f"\nSaved to {LESSONS_PATH.relative_to(ROOT)}. Restart the voice server to use them.")
    else:
        print("\nRun again with --apply to save these for the AI.")


if __name__ == "__main__":
    main()
