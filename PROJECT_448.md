# CMPSC 448 Final Project: Multi-Agent Drive-Thru Order Taker

Copy of "AI order taking" with a multi-agent version added. The original single agent is kept
unchanged and is the **baseline**.

## What's new

| File | What changed |
|---|---|
| `order_agent/multi_agent.py` | **New.** Conversation agent + 3 helper agents (customer-read, validator, critic) |
| `order_agent/agent.py` | `make_agent("multi")` returns the multi-agent version |
| `scripts/eval_orders.py` | 11 harder cases (ids 47-57), `--provider multi`, `--agents`, `--hard`, `--label`, helper-agent stats, full-reply latency |
| `scripts/compare_results.py` | **New.** Turns several eval runs into one Markdown results table for the report |

## The agents

1. **Conversation agent**: the existing Gemma agent. Talks to the customer and proposes tool calls.
2. **Customer-read agent**: before each reply, labels the customer rushed / unsure / normal.
   Rushed skips the drink, round-up and sauce questions; unsure gets one or two suggestions.
3. **Validator agent**: checks every `add_item` / `update_item` against what the customer actually said
   before it runs. A rejection goes back to the conversation agent as an error, so it asks instead.
4. **Critic agent**: when the customer finishes, compares the full transcript to the order and sends any
   mismatches back to be fixed before the read-back (max 2 times per order).

Helper agents return JSON (`format="json"`, temperature 0). If a helper fails, the order continues as if
it had no objection, so a helper can never break an order.

## Setup (one time)

This folder has no `.venv` of its own. Reuse the one from the original project:

```bash
cd ~/Documents/"cmpsc 448 final"
ln -s "../AI order taking/.venv" .venv
```

Make sure Ollama is running.

## Runs for the report

```bash
# 1. Baseline: single agent, all 57 cases, 3 times each
.venv/bin/python scripts/eval_orders.py --provider ollama --repeat 3 --label single

# 2. Full multi-agent system
.venv/bin/python scripts/eval_orders.py --provider multi --repeat 3 --label multi-all

# 3. Ablations (what each helper adds)
.venv/bin/python scripts/eval_orders.py --provider multi --agents validator,critic --repeat 3 --label no-reader
.venv/bin/python scripts/eval_orders.py --provider multi --agents reader,critic --repeat 3 --label no-validator
.venv/bin/python scripts/eval_orders.py --provider multi --agents reader,validator --repeat 3 --label no-critic

# 4. Results table
.venv/bin/python scripts/compare_results.py eval_results/*_single.json eval_results/*_multi-all.json \
    eval_results/*_no-reader.json eval_results/*_no-validator.json eval_results/*_no-critic.json
```

Quick check first: `--only 19 47 50 --label smoke` runs just the off-menu cases.
Faster helpers: set `HELPER_MODEL` in `.env` to a smaller Ollama model.

## Report outline (rubric: 20 points each)

1. **Problem and why multi-agent**: drive-thru order errors; one agent has to talk, track the order,
   read the customer and check itself all at once.
2. **Design and implementation**: the 4 agents, how they communicate (tool results, notes, JSON), and
   how disagreements are resolved (validator rejects, critic sends fixes back).
3. **Evaluation**: 57 scripted conversations (46 original + 11 hard), a rule-based simulated customer,
   single-agent baseline, metrics: pass rate, exact order accuracy, item precision/recall, off-menu
   rejection, script checks, latency. Plus the ablation table.
4. **Lessons learned**: accuracy vs. latency tradeoff, where helpers helped or hurt, limits of a
   simulated customer.
5. **Report quality**: comparison table, a per-case-type table, one architecture diagram.
