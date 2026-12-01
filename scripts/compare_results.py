"""Compare eval runs side by side (for the CMPSC 448 report).

Usage:
    .venv/bin/python scripts/compare_results.py eval_results/*_single.json eval_results/*_multi-all.json ...

Prints a Markdown table (paste it into the report) and writes eval_results/comparison.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ROWS = [
    ("Full pass rate", "pass_rate", "pct"),
    ("Hard-case pass rate", "hard_pass_rate", "pct"),
    ("Exact order accuracy", "exact_order_accuracy", "pct"),
    ("Item recall", "item_recall", "pct"),
    ("Item precision", "item_precision", "pct"),
    ("Line detail accuracy", "line_detail_accuracy", "pct"),
    ("Off-menu rejected", "off_menu_rejected", "raw"),
    ("Script checks passed", "script_checks_passed", "raw"),
    ("Tool error rate", "tool_call_error_rate", "pct"),
    ("Avg customer turns", "avg_customer_turns", "raw"),
    ("First word p50 (s)", "first_word_p50_s", "raw"),
    ("Full reply p50 (s)", "reply_p50_s", "raw"),
    ("Full reply p95 (s)", "reply_p95_s", "raw"),
    ("Conversations", "conversations", "raw"),
]
STAT_ROWS = [
    ("Validator rejections", "validator_rejections"),
    ("Critic problems flagged", "critic_flags"),
    ("Rushed turns detected", "rushed_turns"),
    ("Unsure turns detected", "unsure_turns"),
    ("Helper agent time (s, total)", "helper_seconds"),
]


def fmt(v, kind):
    if v is None:
        return "n/a"
    return f"{100 * v:.1f}%" if kind == "pct" else str(v)


def main(paths):
    if not paths:
        sys.exit(__doc__)
    runs = [json.loads(Path(p).read_text())["summary"] for p in paths]
    names = [r.get("label") or "+".join(r.get("agents", ["?"])) for r in runs]
    out = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(runs)]
    for title, key, kind in ROWS:
        out.append(f"| {title} | " + " | ".join(fmt(r.get(key), kind) for r in runs) + " |")
    for title, key in STAT_ROWS:
        out.append(f"| {title} | " + " | ".join(str(r.get("agent_stats", {}).get(key, "-")) for r in runs) + " |")
    tags = sorted({t for r in runs for t in r.get("by_tag", {})})
    out += ["", "| Case type | " + " | ".join(names) + " |", "|---|" + "---|" * len(runs)]
    for t in tags:
        out.append(f"| {t} | " + " | ".join(r.get("by_tag", {}).get(t, "-") for r in runs) + " |")
    text = "\n".join(out)
    print(text)
    (ROOT / "eval_results" / "comparison.md").write_text(text + "\n")
    print(f"\nSaved {ROOT / 'eval_results' / 'comparison.md'}")


if __name__ == "__main__":
    main(sys.argv[1:])
