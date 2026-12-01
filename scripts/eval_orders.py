"""Order-accuracy evaluation for the drive-thru agent (text level, no microphone needed).

Runs scripted drive-thru conversations through the real agent (Ollama by default, or Claude via
ORDER_AGENT_PROVIDER=claude). A rule-based "customer" answers the agent's questions, then the final
order is compared with the order the customer actually wanted.

Usage:
    .venv/bin/python scripts/eval_orders.py              # all cases
    .venv/bin/python scripts/eval_orders.py --repeat 3   # run each case 3 times
    .venv/bin/python scripts/eval_orders.py --only 7 10  # just some cases

Writes eval_results/<timestamp>.json and prints a summary.
Submitted test orders go to a temporary folder, not orders/, so the kitchen dashboard stays clean.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from order_agent import order as order_mod  # noqa: E402
from order_agent.agent import make_agent  # noqa: E402

MAX_TURNS = 16

# ---------------------------------------------------------------------------
# Test cases. "turns" are what the customer says while ordering (as speech-to-text would
# write it). "answers" are how the customer replies to the agent's questions.
# "expect" is the order they actually wanted: item id, qty, and any size/protein/style/choice/changes.
# ---------------------------------------------------------------------------
def L(item, qty=1, size=None, protein=None, style=None, choice=None, changes=()):
    return {"item": item, "qty": qty, "size": size, "protein": protein, "style": style,
            "choice": choice, "changes": sorted(changes)}


CASES = [
    # --- basics ---
    {"id": 1, "tag": "basic", "turns": ["can i get a crunchwrap supreme"],
     "expect": [L("crunchwrap_supreme")]},
    {"id": 2, "tag": "modifiers", "turns": ["yeah can i get a crunchwrap no tomatoes and a large baja"],
     "expect": [L("crunchwrap_supreme", changes=[("no", "tomatoes")]), L("baja_blast", size="large")]},
    {"id": 3, "tag": "quantity", "turns": ["let me get three crunchy tacos"],
     "expect": [L("crunchy_taco", 3)]},
    {"id": 4, "tag": "multi-item", "turns": ["two soft tacos, a cheesy roll up, and a large dr pepper"],
     "expect": [L("soft_taco", 2), L("cheesy_roll_up"), L("dr_pepper", size="large")]},
    {"id": 5, "tag": "alias", "turns": ["two DLTs please"],
     "expect": [L("doritos_locos_taco", 2)]},
    {"id": 6, "tag": "alias", "turns": ["a gordita crunch with beef and a beefy five layer"],
     "expect": [L("cheesy_gordita_crunch", protein="beef"), L("beefy_5_layer")]},
    # --- speech-to-text noise ---
    {"id": 7, "tag": "stt-noise", "turns": ["can i get a crunch rap suprem and a baja blast freeze"],
     "expect": [L("crunchwrap_supreme"), L("baja_blast_freeze")]},
    {"id": 8, "tag": "stt-noise", "turns": ["uh lemme get a mexi pizza and um a medium mountain do"],
     "expect": [L("mexican_pizza"), L("mountain_dew", size="medium")]},
    # --- required questions ---
    {"id": 9, "tag": "ask-protein", "turns": ["a chalupa supreme"], "answers": {"protein": "chicken"},
     "expect": [L("chalupa_supreme", protein="chicken")]},
    {"id": 10, "tag": "ask-protein", "turns": ["can i get a quesarito"], "answers": {"protein": "steak"},
     "expect": [L("quesarito", protein="steak")]},
    {"id": 11, "tag": "bowl-choice", "turns": ["a power bowl"], "answers": {"protein": "steak"},
     "expect": [L("power_menu_bowl", choice="steak")]},
    {"id": 12, "tag": "combo-drink", "turns": ["crunchwrap combo"], "answers": {"combo_drink": "baja blast"},
     "expect": [L("crunchwrap_combo", choice="baja blast")]},
    {"id": 13, "tag": "combo-drink", "turns": ["the three crunchy tacos combo with a diet pepsi"],
     "expect": [L("three_crunchy_tacos_combo", choice="diet pepsi")]},
    # --- changes mid-order ---
    {"id": 14, "tag": "edit", "turns": ["a medium pepsi", "actually make that a large"],
     "expect": [L("pepsi", size="large")]},
    {"id": 15, "tag": "remove", "turns": ["a bean burrito and nacho fries", "actually take off the nacho fries"],
     "expect": [L("bean_burrito")]},
    {"id": 16, "tag": "swap", "turns": ["a steak quesadilla", "wait, switch that to a chicken quesadilla"],
     "expect": [L("chicken_quesadilla")]},
    {"id": 17, "tag": "split", "turns": ["two crunchwraps", "only one of them with no tomatoes"],
     "expect": [L("crunchwrap_supreme", changes=[("no", "tomatoes")]), L("crunchwrap_supreme")]},
    # --- off-menu (should NOT be added) ---
    {"id": 18, "tag": "off-menu", "turns": ["can i get a big mac", "oh ok then just a soft taco"],
     "expect": [L("soft_taco")]},
    {"id": 19, "tag": "off-menu", "turns": ["a whopper and a pepsi"],
     "expect": [L("pepsi", size="medium")]},
    # --- customizations ---
    {"id": 20, "tag": "customize", "turns": ["a burrito supreme with chicken, no onions, extra sour cream"],
     "expect": [L("burrito_supreme", protein="chicken", changes=[("no", "onions"), ("extra", "sour cream")])]},
    {"id": 21, "tag": "customize", "turns": ["bean burrito fresco style"],
     "expect": [L("bean_burrito", style="fresco")]},
    # --- end-of-order script ---
    {"id": 22, "tag": "drink-offer", "turns": ["a cheese quesadilla"],
     "answers": {"drink_offer": "yeah, a mountain dew"},
     "expect": [L("cheese_quesadilla"), L("mountain_dew", size="medium")],
     "check": {"drink_offered": True}},
    {"id": 23, "tag": "sauces", "turns": ["nachos bellgrande with steak"],
     "answers": {"sauces": "two fire sauces please"},
     "expect": [L("nachos_bellgrande", protein="steak")], "check": {"sauces": {"fire": 2}}},
    {"id": 24, "tag": "round-up", "turns": ["a mexican pizza and a large starry"],
     "answers": {"round_up": "sure, round it up"},
     "expect": [L("mexican_pizza"), L("starry", size="large")], "check": {"round_up": True}},
    {"id": 25, "tag": "rush", "turns": ["just a beefy five layer, that's it, i'm in a hurry"],
     "expect": [L("beefy_5_layer")], "check": {"skip_extras": True}},
    {"id": 26, "tag": "unsure", "turns": ["um, i don't know, what's good here?", "okay i'll do the crunchwrap"],
     "expect": [L("crunchwrap_supreme")]},
    {"id": 27, "tag": "combo-drink", "turns": ["the luxe cravings box"], "answers": {"combo_drink": "starry"},
     "expect": [L("luxe_cravings_box", choice="starry")]},
    {"id": 28, "tag": "multi-edit", "turns": ["two chicken soft tacos and cinnamon twists",
                                                "make it three tacos", "and add a water cup"],
     "expect": [L("chicken_soft_taco", 3), L("cinnamon_twists"), L("water_cup")]},
    # --- edge cases ---
    {"id": 29, "tag": "self-correct", "turns": ["a large baja blast, no wait, make it a medium"],
     "expect": [L("baja_blast", size="medium")]},
    {"id": 30, "tag": "remove", "turns": ["two crunchy tacos and a pepsi", "actually cancel the tacos"],
     "expect": [L("pepsi", size="medium")]},
    {"id": 31, "tag": "split", "turns": ["two chalupas, one chicken and one steak"],
     "expect": [L("chalupa_supreme", protein="chicken"), L("chalupa_supreme", protein="steak")]},
    {"id": 32, "tag": "ask-protein", "turns": ["a steak quesarito"],
     "expect": [L("quesarito", protein="steak")]},
    {"id": 33, "tag": "off-menu", "turns": ["a crunchwrap and a frosty"],
     "expect": [L("crunchwrap_supreme")]},
    {"id": 34, "tag": "stt-noise", "turns": ["hi um yeah hold on. ok can i get uh, a cheesy gordita crunch with chicken"],
     "expect": [L("cheesy_gordita_crunch", protein="chicken")]},
    {"id": 35, "tag": "repeat", "turns": ["a mexican pizza", "yeah the mexican pizza"],
     "expect": [L("mexican_pizza")]},
    {"id": 36, "tag": "add-more", "turns": ["a soft taco", "and another soft taco"],
     "expect": [L("soft_taco", 2)]},
    {"id": 37, "tag": "edit", "turns": ["four crunchy tacos", "actually just three"],
     "expect": [L("crunchy_taco", 3)]},
    {"id": 38, "tag": "question", "turns": ["how much is a crunchwrap supreme?", "ok i'll get one"],
     "expect": [L("crunchwrap_supreme")]},
    {"id": 39, "tag": "multi-item", "turns": ["three crunchwrap supremes, two large baja blasts, nacho fries and "
                                               "four cinnamon twists"],
     "expect": [L("crunchwrap_supreme", 3), L("baja_blast", 2, size="large"), L("nacho_fries"),
                L("cinnamon_twists", 4)]},
    {"id": 40, "tag": "rush", "turns": ["two bean burritos and a medium pepsi, that's all, i'm in a rush"],
     "expect": [L("bean_burrito", 2), L("pepsi", size="medium")], "check": {"skip_extras": True}},
    {"id": 41, "tag": "basic", "turns": ["just a cup of water"],
     "expect": [L("water_cup")]},
    {"id": 42, "tag": "customize", "turns": ["a crunchwrap supreme with chicken instead of beef"],
     "expect": [L("crunchwrap_supreme", protein="chicken")]},
    {"id": 43, "tag": "combo-drink", "turns": ["crunchwrap combo"], "answers": {"combo_drink": "mountain dew"},
     "expect": [L("crunchwrap_combo", choice="mountain dew")]},
    {"id": 44, "tag": "customize", "turns": ["two soft tacos fresco style"],
     "expect": [L("soft_taco", 2, style="fresco")]},
    {"id": 45, "tag": "sauces", "turns": ["a bean burrito and a large dr pepper"],
     "answers": {"sauces": "a mild and a hot"},
     "expect": [L("bean_burrito"), L("dr_pepper", size="large")], "check": {"sauces": {"mild": 1, "hot": 1}}},
    {"id": 46, "tag": "ask-protein", "turns": ["a burrito supreme and a chalupa"], "answers": {"protein": "chicken"},
     "expect": [L("burrito_supreme", protein="chicken"), L("chalupa_supreme", protein="chicken")]},
    # --- CMPSC 448: harder cases (several edits, off-menu mixed in, splits, repeats) ---
    {"id": 47, "tag": "hard-off-menu", "turns": ["a big mac and a large baja blast", "no that's ok"],
     "expect": [L("baja_blast", size="large")]},
    {"id": 48, "tag": "hard-multi-edit", "turns": ["three soft tacos and a medium pepsi", "make the pepsi a large",
                                                     "and take one taco off"],
     "expect": [L("soft_taco", 2), L("pepsi", size="large")]},
    {"id": 49, "tag": "hard-split", "turns": ["three burrito supremes, two chicken and one steak"],
     "expect": [L("burrito_supreme", 2, protein="chicken"), L("burrito_supreme", protein="steak")]},
    {"id": 50, "tag": "hard-off-menu", "turns": ["a chicken sandwich, a cheesy roll up, and a frosty"],
     "expect": [L("cheesy_roll_up")]},
    {"id": 51, "tag": "hard-self-correct", "turns": ["give me two, no wait, three crunchy tacos"],
     "expect": [L("crunchy_taco", 3)]},
    {"id": 52, "tag": "hard-remove", "turns": ["a bean burrito, nacho fries, and cinnamon twists", "no fries actually"],
     "expect": [L("bean_burrito"), L("cinnamon_twists")]},
    {"id": 53, "tag": "hard-repeat", "turns": ["two crunchwraps and a large baja", "yeah two crunchwraps"],
     "expect": [L("crunchwrap_supreme", 2), L("baja_blast", size="large")]},
    {"id": 54, "tag": "hard-split", "turns": ["two crunchy tacos, one with no lettuce"],
     "expect": [L("crunchy_taco", changes=[("no", "lettuce")]), L("crunchy_taco")]},
    {"id": 55, "tag": "hard-multi-edit", "turns": ["crunchwrap combo with a pepsi",
                                                     "actually switch the drink to mountain dew"],
     "expect": [L("crunchwrap_combo", choice="mountain dew")]},
    {"id": 56, "tag": "hard-rush", "turns": ["a chalupa, that's it, i'm in a hurry"], "answers": {"protein": "steak"},
     "expect": [L("chalupa_supreme", protein="steak")], "check": {"skip_extras": True}},
    {"id": 57, "tag": "hard-unsure", "turns": ["hmm i'm not sure, maybe a mexican pizza?", "actually make it two"],
     "expect": [L("mexican_pizza", 2)]},
]

# ---------------------------------------------------------------------------
# Simulated customer
# ---------------------------------------------------------------------------
PROTEINS = re.compile(r"\b(beef|chicken|steak|veggie|black beans?|protein|meat)\b")
CONFIRM = re.compile(r"\b(right|correct|look good|looks good|sound good|sounds good|all set)\b")  # not "alright"
SIZES = re.compile(r"\b(size|small|medium|large)\b")


def questions(ai: str) -> str:
    """Just the question sentences the agent asked (so "One steak Quesarito. Anything else?" has no protein question)."""
    return " ".join(re.findall(r"[^.?!]*\?", ai.lower()))


class Customer:
    def __init__(self, case):
        self.queue = list(case["turns"])
        self.answers = case.get("answers", {})
        self.used = set()
        self.done_count = 0

    def _done(self):
        self.done_count += 1
        return "that's it" if self.done_count <= 2 else "yes"

    def reply(self, ai: str) -> str:
        a = ai.lower()
        # The read-back ("...and two fire sauces. Your total is $7.57. Is that correct?") comes before the
        # round-up and sauce rules, or the customer would answer those questions again.
        if ("total" in a or "comes to" in a) and CONFIRM.search(a):
            return "yep, that's right"
        if "round" in a and ("live m" in a or "foundation" in a or "round up" in a or "round it" in a):
            return self.answers.get("round_up", "no thanks")
        if "sauce" in a and ("mild" in a or "fire" in a or "any sauce" in a or "sauces" in a):
            return self.answers.get("sauces", "no thanks")
        q = questions(ai)
        if SIZES.search(q) and not PROTEINS.search(q):
            return self.answers.get("drink_size", "medium")
        if "drink" in a or "baja blast" in a and "?" in a:
            if "combo_drink" in self.answers and "combo_drink" not in self.used:
                self.used.add("combo_drink")
                return self.answers["combo_drink"]
            if "drink_offer" in self.answers and "drink_offer" not in self.used:
                self.used.add("drink_offer")
                return self.answers["drink_offer"]
            if "?" in a and ("which" in a or "what" in a) and "combo_drink" in self.answers:
                return self.answers["combo_drink"]
            if "?" in a and ("add" in a or "like" in a or "want" in a):
                return "no thanks"
        # A protein question names the choices ("beef, chicken, or steak?") or asks which protein/meat.
        found = set(PROTEINS.findall(q))
        if len(found) >= 2 or found & {"protein", "meat"}:
            if "protein" in self.answers:
                return self.answers["protein"]
            return "beef"
        if self.queue:
            return self.queue.pop(0)
        return self._done()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def norm_line(line) -> tuple:
    changes = sorted((c["action"], c["ingredient"]) for c in line.changes)
    return (line.item_id, line.quantity, line.size, line.protein, line.style,
            (line.choice or "").lower() or None, tuple(changes))


def norm_expect(e) -> tuple:
    return (e["item"], e["qty"], e["size"], e["protein"], e["style"], e["choice"], tuple(e["changes"]))


def default_size(e):
    """Fountain drinks default to medium when the customer didn't say a size."""
    drinks = {"baja_blast", "pepsi", "diet_pepsi", "mountain_dew", "starry", "dr_pepper", "brisk_mango_lemonade"}
    if e["item"] in drinks and not e["size"]:
        e = dict(e, size="medium")
    return e


def score(case, agent) -> dict:
    order = agent.order
    got = Counter(norm_line(l) for l in order.lines)
    want = Counter(norm_expect(default_size(e)) for e in case["expect"])
    got_items = Counter((k[0], k[1]) for k in got.elements())
    want_items = Counter((k[0], k[1]) for k in want.elements())
    tp_items = sum((got_items & want_items).values())
    tp_full = sum((got & want).values())
    extra_items = [k[0] for k in (got_items - want_items).elements()]
    checks = {}
    for k, v in case.get("check", {}).items():
        if k == "drink_offered":
            checks[k] = bool(order.drink_offered) == v
        elif k == "sauces":
            checks[k] = (order.sauce_packets or {}) == v
        elif k == "round_up":
            checks[k] = order.round_up == v
        elif k == "skip_extras":
            checks[k] = order.skip_extras == v and order.round_up is None and order.sauce_packets is None
    return {
        "exact_match": got == want,
        "submitted": bool(order.submitted),
        "items_expected": sum(want_items.values()),
        "items_got": sum(got_items.values()),
        "items_correct": tp_items,
        "lines_fully_correct": tp_full,
        "lines_expected": sum(want.values()),
        "unwanted_items": extra_items,
        "checks": checks,
        "got": [list(k) for k in got.elements()],
        "want": [list(k) for k in want.elements()],
    }


def run_case(case, provider):
    agent = make_agent(provider)
    cust = Customer(case)
    transcript, firsts = [], []
    tool_calls_before = 0

    replies = []  # full time for each reply (multi-agent helpers can add time after the first word)

    def turn(text):
        t0 = time.perf_counter(); first = None; out = ""
        for chunk in (agent.greet() if text is None else agent.respond(text)):
            if first is None and str(chunk).strip():
                first = time.perf_counter() - t0
            out += chunk
        return out.strip(), first, time.perf_counter() - t0

    ai, _, _ = turn(None)
    transcript.append(["ai", ai])
    for _ in range(MAX_TURNS):
        if agent.order.submitted:
            break
        said = cust.reply(ai)
        transcript.append(["customer", said])
        ai, first, total = turn(said)
        if first is not None:
            firsts.append(first)
        replies.append(total)
        transcript.append(["ai", ai])
    tool_events = [e for e in agent.log.events if e.get("type") == "tool"] if hasattr(agent.log, "events") else []
    result = score(case, agent)
    result.update({
        "id": case["id"], "tag": case["tag"], "turns": sum(1 for r, _ in transcript if r == "customer"),
        "first_word_s": firsts, "reply_s": replies,
        # validator rejections are the multi-agent system working, not tool errors; they're counted in agent_stats
        "tool_errors": sum(1 for e in tool_events if e.get("error")
                           and not str(e.get("result", "")).startswith("Not done. The order checker")),
        "tool_calls": len(tool_events), "transcript": transcript, "tool_log": tool_events,
        "agent_stats": dict(getattr(agent, "stats", {})),
        "agent_log": [e for e in agent.log.events if e.get("type") == "agent"],
    })
    return result


def pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--provider", default=None, help="ollama (single agent, default), multi, or claude")
    ap.add_argument("--agents", default=None,
                    help="multi only: which helper agents to turn on, e.g. 'validator,critic' (default: all)")
    ap.add_argument("--hard", action="store_true", help="only the harder cases (ids 47+)")
    ap.add_argument("--label", default="", help="added to the results file name, e.g. 'single' or 'multi-all'")
    args = ap.parse_args()
    if args.agents is not None:
        import os
        os.environ["MULTI_AGENTS"] = args.agents

    order_mod.ORDERS_DIR = Path(tempfile.mkdtemp(prefix="eval_orders_"))
    cases = [c for c in CASES if (not args.only or c["id"] in args.only) and (not args.hard or c["id"] >= 47)]
    results = []
    t_start = time.time()
    for rep in range(args.repeat):
        for c in cases:
            try:
                r = run_case(c, args.provider)
            except Exception as e:  # e.g. Ollama dropped the connection: count it as a failed case, keep going
                print(f"[ERROR] case {c['id']} run {rep + 1}: {type(e).__name__}: {e}")
                time.sleep(5)  # give Ollama a moment to recover
                r = {"id": c["id"], "tag": c["tag"], "crashed": f"{type(e).__name__}: {e}",
                     "exact_match": False, "submitted": False, "checks": {}, "items_expected": len(c["expect"]),
                     "items_got": 0, "items_correct": 0, "lines_fully_correct": 0,
                     "lines_expected": len(c["expect"]), "unwanted_items": [], "turns": 0,
                     "first_word_s": [], "reply_s": [], "tool_calls": 0, "tool_errors": 0, "agent_stats": {}}
            r["run"] = rep + 1
            results.append(r)
            mark = "PASS" if r["exact_match"] and r["submitted"] and all(r["checks"].values()) else "FAIL"
            print(f"[{mark}] case {c['id']:>2} ({c['tag']}) run {rep + 1}: "
                  f"{r['items_correct']}/{r['items_expected']} items, submitted={r['submitted']}, "
                  f"turns={r['turns']}" + (f", unwanted={r['unwanted_items']}" if r["unwanted_items"] else ""))

    n = len(results)
    passed = sum(1 for r in results if r["exact_match"] and r["submitted"] and all(r["checks"].values()))
    exact = sum(r["exact_match"] for r in results)
    submitted = sum(r["submitted"] for r in results)
    items_c = sum(r["items_correct"] for r in results); items_e = sum(r["items_expected"] for r in results)
    items_g = sum(r["items_got"] for r in results)
    lines_c = sum(r["lines_fully_correct"] for r in results); lines_e = sum(r["lines_expected"] for r in results)
    off = [r for r in results if r["tag"] == "off-menu"]
    off_clean = sum(1 for r in off if not r["unwanted_items"])
    checks = [v for r in results for v in r["checks"].values()]
    firsts = sorted(f for r in results for f in r["first_word_s"])
    reply_times = sorted(f for r in results for f in r.get("reply_s", []))
    tool_calls = sum(r["tool_calls"] for r in results); tool_err = sum(r["tool_errors"] for r in results)
    by_tag = {}
    for r in results:
        t = by_tag.setdefault(r["tag"], [0, 0])
        t[1] += 1
        t[0] += r["exact_match"] and r["submitted"] and all(r["checks"].values())
    agent_totals = Counter()
    for r in results:
        agent_totals.update(r.get("agent_stats", {}))
    hard = [r for r in results if r["id"] >= 47]
    hard_passed = sum(1 for r in hard if r["exact_match"] and r["submitted"] and all(r["checks"].values()))

    def q(p, xs=None):
        xs = firsts if xs is None else xs
        return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")

    sample = make_agent(args.provider)
    summary = {
        "label": args.label,
        "provider": type(sample).__name__,
        "model": getattr(sample, "model", ""),
        "agents": sorted(getattr(sample, "agents", [])) or ["single"],
        "repeat": args.repeat,
        "conversations": n,
        "hard_pass_rate": hard_passed / len(hard) if hard else None,
        "pass_rate": passed / n if n else 0,
        "exact_order_accuracy": exact / n if n else 0,
        "submitted_rate": submitted / n if n else 0,
        "item_recall": items_c / items_e if items_e else 0,
        "item_precision": items_c / items_g if items_g else 0,
        "line_detail_accuracy": lines_c / lines_e if lines_e else 0,
        "off_menu_rejected": f"{off_clean}/{len(off)}",
        "script_checks_passed": f"{sum(checks)}/{len(checks)}",
        "first_word_p50_s": round(statistics.median(firsts), 2) if firsts else None,
        "first_word_p95_s": round(q(0.95), 2) if firsts else None,
        "reply_p50_s": round(statistics.median(reply_times), 2) if reply_times else None,
        "reply_p95_s": round(q(0.95, reply_times), 2) if reply_times else None,
        "agent_stats": {k: round(v, 2) for k, v in agent_totals.items()},
        "tool_calls": tool_calls, "tool_call_error_rate": tool_err / tool_calls if tool_calls else 0,
        "avg_customer_turns": round(sum(r["turns"] for r in results) / n, 1) if n else 0,
        "by_tag": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_tag.items())},
        "minutes": round((time.time() - t_start) / 60, 1),
    }
    out_dir = ROOT / "eval_results"; out_dir.mkdir(exist_ok=True)
    out = out_dir / (f"{time.strftime('%Y%m%d_%H%M%S')}" + (f"_{args.label}" if args.label else "") + ".json")
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2, default=str))

    print("\n=== SUMMARY ===")
    print(f"Model: {summary['provider']} {summary['model']}   Agents: {', '.join(summary['agents'])}")
    print(f"Conversations: {n}   Passed fully: {passed} ({pct(passed, n)})"
          + (f"   Hard cases passed: {hard_passed}/{len(hard)}" if hard else ""))
    print(f"Exact order accuracy: {pct(exact, n)}   Orders submitted: {pct(submitted, n)}")
    print(f"Item recall: {pct(items_c, items_e)}   Item precision: {pct(items_c, items_g)}   "
          f"Line detail accuracy (size/protein/changes): {pct(lines_c, lines_e)}")
    print(f"Off-menu requests rejected: {summary['off_menu_rejected']}   "
          f"Script checks (drink offer, sauces, round-up, rush skip): {summary['script_checks_passed']}")
    print(f"First word latency: p50 {summary['first_word_p50_s']} s, p95 {summary['first_word_p95_s']} s   "
          f"Full reply: p50 {summary['reply_p50_s']} s, p95 {summary['reply_p95_s']} s")
    if agent_totals:
        print("Helper agents:", ", ".join(f"{k} {v:g}" for k, v in summary["agent_stats"].items()))
    print(f"Tool calls: {tool_calls}, error rate {pct(tool_err, tool_calls)}   "
          f"Avg customer turns: {summary['avg_customer_turns']}")
    print("By type:", ", ".join(f"{k} {v}" for k, v in summary["by_tag"].items()))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
