# AI Order Taking

A voice agent that customers talk to naturally to place an order, which then lands in an ordering system.

**Primary goal:** the conversation should feel fluid and human — fast replies, natural phrasing, handles interruptions, never robotic.

---

## How it works (high level)

```
Customer speaks
   │
   ▼
[Mic / phone audio] ──► [Voice Activity Detection + turn detection]
                                 │
                                 ▼
                        [Speech-to-Text (streaming)]
                                 │
                                 ▼
                        [LLM "brain" + tools]  ◄──► [Menu + Order state]
                                 │                        │
                                 ▼                        ▼
                        [Text-to-Speech (streaming)]   [Order system / POS / DB]
                                 │
                                 ▼
                           Customer hears reply
```

Two ways to build it:

| Approach | How | Pros | Cons |
|---|---|---|---|
| **A. Cascaded pipeline** (STT → LLM → TTS) | Stream each stage, overlap them | Full control over voice, model, logic; easier to debug | More pieces to tune for latency |
| **B. Speech-to-speech model** | One realtime model hears audio and speaks back | Lowest latency, very natural prosody | Less control over voice/logic; can be pricier |

Recommended start: **cascaded pipeline using a voice-agent framework** (e.g. Pipecat or LiveKit Agents), because they already solve the hard "feels natural" parts below.

---

## What makes a voice AI *not* sound weird

1. **Low latency** — target < 800 ms from when the customer stops talking to when the AI starts. Stream everything; start speaking the first sentence while the rest is still generating.
2. **Smart turn detection** — don't cut people off mid-thought ("I'll get a... um... large pepperoni"), but don't leave awkward silence either. Use a semantic end-of-turn model, not just a silence timer.
3. **Barge-in / interruptions** — if the customer talks over the AI, it stops immediately and listens.
4. **Short, spoken-style replies** — one question at a time, 1–2 sentences, contractions, no lists or markdown read aloud.
5. **Natural voice** — high-quality streaming TTS voice; say prices/numbers the way people say them ("twelve ninety-nine", not "12.99 dollars").
6. **Backchannels & fillers (sparingly)** — "Got it.", "Sure thing.", "Mm-hm" make it feel alive.
7. **Confirm without being robotic** — repeat back the order once at the end, not after every item.
8. **Graceful recovery** — if it mishears, ask casually ("Sorry, was that medium or large?") instead of "I did not understand your request."

---

## Order logic

- **Menu as structured data** (JSON/DB): items, sizes, modifiers, prices, availability.
- **LLM uses tools** instead of free-text guessing:
  - `add_item(item, size, modifiers, qty)`
  - `remove_item(...)` / `update_item(...)`
  - `get_order_summary()`
  - `submit_order(name, phone, pickup/delivery)`
- **Order state lives in code**, not in the model's memory → accurate totals, no hallucinated items.
- Submitted orders go to a database/dashboard first; later integrate a real POS (Square, Toast, Clover, etc.).

---

## Build phases

1. **Text prototype** — chat with the agent by typing; nail the menu, tools, and personality.
2. **Voice in the browser** — add streaming STT + TTS, measure latency, tune turn-taking and interruptions.
3. **Order dashboard** — simple web page that shows incoming orders live.
4. **Phone line** — connect a real phone number (e.g. Twilio) so customers can call.
5. **Polish** — voice selection, edge cases (out of stock, changes mid-order, unclear speech), analytics.

---

## Menu

Using the **Taco Bell menu** as an unofficial demo — see [data/menu.json](data/menu.json).

- 46 items across tacos, burritos, specialties, nachos & sides, bowls, sweets, drinks, and combos.
- Taco Bell–style customizations: `no` / `easy` / `extra` / `add` ingredient, protein swaps, Fresco style, "make it Supreme", drink sizes, free sauce packets.
- `aliases` capture how people actually say things ("crunch wrap", "DLT", "baja", "gordita crunch") so speech-to-text output maps to the right item.
- `spoken` tells the AI how to say an item out loud ("Beefy Five-Layer Burrito").
- Prices are approximate and vary by location.
- This is a personal/learning project; don't deploy it publicly under the Taco Bell name or branding without permission.

Example conversation the agent should handle smoothly:

> **AI:** Hey, welcome to Taco Bell! What can I get started for you?
> **Customer:** Yeah, can I get a crunchwrap, uh, no tomatoes, and a large baja.
> **AI:** Crunchwrap Supreme, no tomatoes, and a large Baja Blast. Anything else?
> **Customer:** Actually make that two crunchwraps.
> **AI:** Sure, two Crunchwraps, both no tomatoes?
> **Customer:** Just one.
> **AI:** Got it. Anything else for you?

## Running the text prototype (Phase 1)

Runs fully on your Mac with **Ollama** (default model: `gemma4:26b-a4b-it-qat`). No API key needed.
Python 3.12, with the dependencies already installed in `.venv/`.

1. Make sure Ollama is running (the menu bar app, or `ollama serve`).
2. Chat with the agent:
   ```bash
   .venv/bin/python chat.py
   ```
   Type `order` to see the current order and `quit` to leave. Submitted orders are saved in `orders/`.
3. Run a scripted test conversation, with timings:
   ```bash
   .venv/bin/python scripts/demo_order.py
   ```
4. Run the order-logic tests (no model needed):
   ```bash
   .venv/bin/python -m pytest -q
   ```

Settings go in `.env` (copy `.env.example`): switch models with `OLLAMA_MODEL`, or set
`ORDER_AGENT_PROVIDER=claude` plus `ANTHROPIC_API_KEY` to use Claude instead.

### Code layout

| File | What it does |
|---|---|
| `order_agent/menu.py` | Loads `data/menu.json`, matches spoken names/aliases (with typo tolerance) |
| `order_agent/order.py` | Order state, validation, pricing, tax, saving submitted orders |
| `order_agent/prompts.py` | The system prompt: personality and voice-style rules |
| `order_agent/agent.py` | Shared ordering tools, and `make_agent()` which picks the AI provider |
| `order_agent/ollama_agent.py` | Local model via Ollama, streamed, thinking off for speed |
| `order_agent/claude_agent.py` | Claude via the Anthropic API (optional) |
| `chat.py` | Typed chat for testing; shows time-to-first-word for each reply |
| `scripts/demo_order.py` | Scripted drive-thru order to check accuracy and speed |
| `order_agent/conversation_log.py` | Saves each conversation to `conversations/` |
| `scripts/review_conversations.py` | Stats from saved conversations, and lessons for the AI |
| `order_agent/store.py` | Submitted orders and their kitchen status (new, preparing, ready, completed) |
| `voice_server.py` | Voice ordering page, the order dashboard, and their live connections |
| `web/index.html` / `web/dashboard.html` | The ordering page and the kitchen dashboard |
| `tests/test_order.py` | Tests for matching, pricing, edits, submitting, speech chunking, and the order store |

First measured results with Gemma 4 26B-A4B on an M2 Max: about 1 second to the first word,
and the scripted order came out exactly right in repeated runs. The very first reply after
starting can take a few seconds while the model loads.

## Voice in the browser (Phase 2)

Everything runs on your Mac: no cloud services, no API keys.

```
mic → voice detection (in the browser, Silero VAD)
    → Whisper large-v3-turbo (speech-to-text, mlx-whisper)
    → agent on Ollama (streamed)
    → split into sentences → Kokoro voice (text-to-speech) → speaker
```

**Run it**

1. One time: download the voice models (~2 GB):
   ```bash
   .venv/bin/python scripts/download_models.py
   ```
2. Start the server (takes ~20 s to load the models):
   ```bash
   .venv/bin/python voice_server.py
   ```
3. Open **http://localhost:8000** in Chrome, press **Start order**, allow the mic, and talk.
   Headphones work best, so the mic doesn't pick up the AI's own voice.

**What makes it feel natural**
- The AI starts talking after its *first sentence* is ready, not after the whole reply.
- You can interrupt: when you start talking the AI pauses instantly. A cough or noise and it carries on;
  real speech and it stops and listens.
- Whisper is primed with menu words so "Crunchwrap" and "Baja Blast" come through right.
- Short spoken names ("Doritos Locos Taco", not the full official name).
- The moment the order changes, it says a quick "Got it." / "Okay." / "Sure." from pre-made audio,
  while the model writes the rest of its reply. If the reply also opens with "Got it", that part is
  dropped so it isn't said twice.
- The first spoken piece is cut at the first comma ("Sure thing,") because a short piece is voiced in
  ~0.2 s; the rest is spoken in whole sentences.

**Tuning knobs**
- How long you can pause before it replies: `redemptionFrames` in `web/index.html` (7 ≈ 0.65 s).
- Voice and speed: `TTS_VOICE`, `TTS_SPEED` in `.env`.
- The order panel and timings (speech-to-text time, and "you stopped → AI started") show on the page.

**Measured on an M2 Max:** speech-to-text ~0.4 s; the AI starts speaking ~1.0–1.7 s after you stop
(was ~2–2.8 s before the quick acknowledgement). Add the ~0.65 s pause the browser waits to be sure
you've finished talking.

**Check without a mic:** `.venv/bin/python scripts/voice_selftest.py` speaks sample customer lines with a
second voice, runs them through the whole pipeline, prints timings, and saves the AI's reply audio.

## The drive-thru script

The AI follows a set script, and the code enforces the order of the steps (the AI can't skip one by accident):

1. **Greeting:** one of the lines in `greetings` in [data/menu.json](data/menu.json), picked at random.
   The audio is made ahead of time, so it plays instantly.
2. **Taking the order:** items that come in several proteins (Chalupa Supreme, Cheesy Gordita Crunch,
   Burrito Supreme, Quesarito, Nachos BellGrande, Grilled Cheese Burrito) need a protein. If the customer
   doesn't say one, the AI asks "beef, chicken, steak, or black bean?". To change which items ask, edit
   `ask_protein` on that item in `data/menu.json`.
3. **Drink offer:** if there's no drink (or combo) in the order: "Would you like to add a drink?"
4. **Round-up:** "Would you like to round up your total to nine dollars for the Live Más Foundation?"
5. **Sauces:** mild, hot, fire, or diablo packets for the whole order.
6. **Read-back:** every item with its changes, the sauces and the total, then "Is that correct?"
7. **Send to the kitchen:** no name is asked for. Each order gets a number (101, 102, ... starting over
   each day), which the kitchen screen shows.

**Reading the customer**
- **In a rush** ("that's it", short answers, says they're in a hurry): skips the drink, round-up and sauce
  questions and keeps the read-back short. Things the order truly needs, like the protein, are still asked.
- **Unsure** ("um", "I don't know", "what's good?"): suggests one or two popular items, or a drink or side.
  Whisper is primed to keep the "um"s and "uh"s in the transcript, so the AI can tell.
- **Everyone else:** no upselling; just the script.

## Learning from conversations

Every conversation is saved to `conversations/<date>/` (from the voice page and from `chat.py`), even
when the customer leaves without ordering. Each file has every line said by both sides, whether the
customer cut the AI off, every order-system call and error, timings, and how it ended.

To review them:
```bash
.venv/bin/python scripts/review_conversations.py
```
This prints the numbers (orders finished vs. abandoned, drink offers accepted, round-up yes rate,
speed, interruptions, things customers asked for that didn't match the menu) and has the local model
read recent conversations and suggest lessons. To have the AI use those lessons:
```bash
.venv/bin/python scripts/review_conversations.py --apply
```
That writes them to `data/lessons.md`, which the AI reads when the server starts. You can edit or
delete any line there by hand. Conversation files contain what customers said, so they're kept out of git.

## Order dashboard (Phase 3)

A kitchen screen that shows orders live. It runs inside the voice server:

```bash
.venv/bin/python voice_server.py
```

Then open **http://localhost:8000/dashboard** (or click "Kitchen view" on the ordering page).

- **Now ordering:** customers who are still talking to the AI, with their cart filling in live,
  what they last said, and whether the AI is listening, thinking or talking.
- **New → Preparing → Ready:** each submitted order is a card with the name, order number, a timer
  (turns amber after 5 minutes, red after 10), every item with its changes (*no tomatoes* in red,
  *extra cheese* highlighted), drive-thru/pickup, and the total. One button moves it to the next step.
- **Recently done:** finished and cancelled orders, with how long each took, and a Recall button
  to put one back on the board.
- Header: open orders, average wait, orders done today and sales today. "Sound on" plays a
  chime when a new order arrives.

Orders are still saved as files in `orders/`, and the status is saved in the same file, so the board
survives a restart. Orders placed from `chat.py` show up too (the server checks the folder every second).
Several screens can have the dashboard open at once; they all stay in sync.

## Open decisions

- Phone line (e.g. Twilio) after the browser version feels right?
- Even faster replies: a smaller Whisper model, a shorter end-of-turn pause, or a smaller LLM.
