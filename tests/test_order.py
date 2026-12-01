"""Order logic tests: no API key needed.  Run: .venv/bin/python -m pytest -q"""

import json

import pytest

from order_agent import order as order_mod
from order_agent.agent import BaseAgent
from order_agent.menu import Menu
from order_agent.order import Order, OrderError

MENU = Menu()


@pytest.fixture
def order(tmp_path, monkeypatch):
    monkeypatch.setattr(order_mod, "ORDERS_DIR", tmp_path)
    return Order(MENU)


@pytest.mark.parametrize("said,expected", [
    ("crunch wrap", "crunchwrap_supreme"),
    ("Crunchwrap Supreme", "crunchwrap_supreme"),
    ("DLT", "doritos_locos_taco"),
    ("baja", "baja_blast"),
    ("gordita crunch", "cheesy_gordita_crunch"),
    ("mexi pizza", "mexican_pizza"),
    ("beefy five layer", "beefy_5_layer"),
    ("chalupa supreme", "chalupa_supreme"),
    ("crunchwrap suprem", "crunchwrap_supreme"),  # small typo / mishearing
])
def test_find(said, expected):
    assert MENU.find(said).id == expected


def test_unknown_item_suggests(order):
    with pytest.raises(OrderError, match="isn't on the menu"):
        order.add_item("big mac")


def test_add_with_changes_and_pricing(order):
    r = order.add_item("crunchwrap", quantity=2, protein="steak",
                       changes=[{"action": "no", "ingredient": "tomatoes"},
                                {"action": "add", "ingredient": "guacamole"}])
    # 5.69 + 1.00 steak + 1.00 guac = 7.69 each
    assert r["line_total"] == pytest.approx(15.38)
    assert "no tomatoes" in r["added"]


def test_cant_remove_missing_ingredient(order):
    with pytest.raises(OrderError, match="doesn't have"):
        order.add_item("bean burrito", changes=[{"action": "no", "ingredient": "lettuce"}])


def test_drink_sizes(order):
    assert order.add_item("baja blast")["line_total"] == pytest.approx(2.59)  # default medium
    assert order.add_item("pepsi", size="large")["line_total"] == pytest.approx(2.89)
    with pytest.raises(OrderError):
        order.add_item("pepsi", size="giant")
    with pytest.raises(OrderError, match="sizes"):
        order.add_item("crunchy taco", size="large")


def test_required_choices(order):
    with pytest.raises(OrderError, match="needs a protein"):
        order.add_item("power bowl")
    assert order.add_item("power bowl", choice="steak")["line_total"] == pytest.approx(8.49)
    # protein given instead of choice is accepted too
    assert order.add_item("power bowl", protein="chicken")["line_total"] == pytest.approx(7.49)
    with pytest.raises(OrderError, match="drink"):
        order.add_item("luxe cravings box")
    r = order.add_item("cravings box", choice="baja")
    assert "Baja Blast" in r["added"]


def test_update_and_remove(order):
    order.add_item("crunchy taco", quantity=3)
    order.add_item("nacho fries")
    order.update_item(1, quantity=2, style="supreme")
    assert order.lines[0].quantity == 2
    assert order.lines[0].unit_price == pytest.approx(2.69)
    order.remove_item(2)
    assert len(order.lines) == 1
    with pytest.raises(OrderError, match="no line"):
        order.remove_item(5)


def test_submit_writes_file(order, tmp_path):
    with pytest.raises(OrderError, match="empty"):
        order.submit()
    order.add_item("cheesy gordita crunch", protein="beef")
    result = order.submit()
    assert result["order_number"] == 101
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert saved["order_number"] == 101 and saved["order_type"] == "drive_thru"
    assert saved["customer_name"] is None
    assert saved["total"] == pytest.approx(round(4.69 * 1.0825, 2))
    with pytest.raises(OrderError, match="already"):
        order.add_item("crunchy taco")


def test_tool_dispatch_turns_errors_into_messages(monkeypatch, tmp_path):
    monkeypatch.setattr(order_mod, "ORDERS_DIR", tmp_path)
    agent = BaseAgent()  # no model calls in this test
    out, err = agent.run_tool("add_item", {"item": "crunchwrap"})
    assert not err and json.loads(out)["line_number"] == 1
    out, err = agent.run_tool("add_item", {"item": "whopper"})
    assert err
    out, err = agent.run_tool("add_item", {"itm": "taco"})  # malformed input
    assert err
    out, err = agent.run_tool("delete_everything", {})
    assert err


def test_menu_prompt_mentions_every_item():
    text = MENU.as_prompt_text()
    assert all(i.name in text for i in MENU.items.values())


# ---------- speed helpers: quick acknowledgement + speech chunking ----------
from order_agent.agent import AckStripper, strip_leading_ack  # noqa: E402
from voice.tts import SentenceChunker  # noqa: E402


def test_strip_leading_ack_drops_repeat_acknowledgement():
    assert strip_leading_ack("Got it. Got it, a large Baja Blast.") == "A large Baja Blast."
    assert strip_leading_ack("No problem, I'll make that a medium.") == "I'll make that a medium."
    assert strip_leading_ack("Okay, so you've got two tacos.") == "You've got two tacos."
    assert strip_leading_ack("Anything else?") == "Anything else?"
    assert strip_leading_ack("Surely not") == "Surely not"


def test_ack_stripper_streams():
    s = AckStripper()
    out = "".join(s.feed(t) for t in ["Sure", " thing", "! Two", " soft tacos", " added. Anything else?"])
    assert out + s.flush() == "Two soft tacos added. Anything else?"


def _chunks(text):
    c, out = SentenceChunker(), []
    for word in text.split(" "):
        out += c.feed(word + " ")
    return out + c.flush()


def test_chunker_starts_with_a_short_piece_then_sentences():
    assert _chunks("Sure thing, two tacos. Anything else for you?") == \
        ["Sure thing,", "two tacos.", "Anything else for you?"]
    assert _chunks("Oh, that's four fifty. Anything else?") == ["Oh, that's four fifty.", "Anything else?"]
    assert _chunks("Your total is $4.50, pull forward.") == ["Your total is $4.50,", "pull forward."]


# ---------- order dashboard store ----------
from order_agent.store import OrderStore  # noqa: E402


def test_store_tracks_status_and_saves_it(tmp_path, monkeypatch):
    import order_agent.order as order_mod
    monkeypatch.setattr(order_mod, "ORDERS_DIR", tmp_path)
    o = Order(MENU)
    o.add_item("crunchwrap", changes=[{"action": "no", "ingredient": "tomatoes"}])
    o.submit()
    oid = o.submitted["order_id"]

    store = OrderStore(tmp_path)
    assert [r["order_id"] for r in store.refresh()[0]] == [oid]
    assert store.refresh() == ([], [])  # nothing new the second time
    assert store.all()[0]["status"] == "new"

    store.set_status(oid, "preparing")
    assert json.loads((tmp_path / f"{oid}.json").read_text())["status"] == "preparing"
    assert OrderStore(tmp_path).refresh()[0][0]["status"] == "preparing"  # survives a restart

    (tmp_path / f"{oid}.json").unlink()
    assert store.refresh() == ([], [oid])  # deleted files drop off the board
    assert store.all() == []


def test_store_reads_old_order_files_without_status(tmp_path):
    (tmp_path / "OLD123.json").write_text(json.dumps(
        {"order_id": "OLD123", "created_at": "2026-11-16 10:00:00", "customer_name": "Al",
         "order_type": "pickup", "items": [], "subtotal": 0, "tax": 0, "total": 0}))
    rec = OrderStore(tmp_path).refresh()[0][0]
    assert rec["status"] == "new" and rec["created_ts"] > 0


# ---------- drive-thru script ----------
def test_protein_choice_items_must_be_asked(order):
    with pytest.raises(OrderError, match="beef, chicken, steak, black bean"):
        order.add_item("chalupa supreme")
    order.add_item("chalupa supreme", protein="chicken")
    assert "chicken" in order.summary()["lines"][0]["item"]
    order.add_item("crunchwrap supreme")  # no protein choice for this one: added as is


def test_script_steps_round_up_then_sauces_then_read_back(order):
    order.add_item("crunchwrap supreme")  # 5.69 + tax = 6.16
    assert "add one" in order.checkout()["next_step"]  # no drink yet: offer one
    assert "round up" in order.answer_drink_offer(False)["next_step"]
    r = order.set_round_up(True)
    assert r["round_up"] == pytest.approx(0.84) and r["total"] == 7.00
    assert "sauces" in r["next_step"]
    r = order.set_sauces([{"sauce": "fire", "quantity": 2}, {"sauce": "Diablo sauce"}])
    assert r["sauces"] == {"fire": 2, "diablo": 1}
    assert "Read the whole order back" in r["next_step"]


def test_rushed_customer_skips_extra_questions(order):
    order.add_item("bean burrito")
    assert "Read the whole order back" in order.checkout(customer_in_a_rush=True)["next_step"]
    assert order.summary()["round_up"] == 0


def test_order_numbers_count_up(tmp_path, monkeypatch):
    import order_agent.order as order_mod
    monkeypatch.setattr(order_mod, "ORDERS_DIR", tmp_path)
    numbers = []
    for _ in range(3):
        o = Order(MENU)
        o.add_item("bean burrito")
        numbers.append(o.submit()["order_number"])
    assert numbers == [101, 102, 103]


def test_drink_offer_only_without_a_drink(order):
    order.add_item("bean burrito")
    assert "add one" in order.checkout()["next_step"]
    assert "which one" in order.answer_drink_offer(True)["next_step"]
    order.add_item("pepsi")
    assert "round up" in order.next_step()


def test_naming_a_drink_answers_the_offer(order):
    order.add_item("bean burrito")
    order.checkout()
    order.add_item("baja blast", size="large")
    assert order.wants_drink is True


def test_combo_counts_as_a_drink(order):
    order.add_item("crunchwrap combo", choice="pepsi")
    assert "round up" in order.checkout()["next_step"]


# ---------- conversation log ----------
def test_conversation_is_saved_with_outcome(tmp_path):
    agent = BaseAgent()
    list(agent.greet())
    assert agent.log.save(agent.order, tmp_path) is None  # nobody talked: nothing saved
    agent.log.add("customer", text="a bean burrito please")
    agent.run_tool("add_item", {"item": "bean burrito"})
    agent.run_tool("add_item", {"item": "big mac"})
    path = agent.log.save(agent.order, tmp_path)
    rec = json.loads(path.read_text())
    assert rec["outcome"] == "abandoned"
    assert [e["type"] for e in rec["events"]] == ["ai", "customer", "tool", "tool"]
    assert rec["events"][3]["error"] is True
    assert rec["final_order"]["lines"][0]["item"] == "Bean Burrito"


def test_only_count_splits_a_line(order):
    order.add_item("crunchwrap supreme", quantity=2)
    r = order.update_item(1, changes=[{"action": "no", "ingredient": "tomatoes"}], only_count=1)
    assert [(l.quantity, l.changes) for l in order.lines] == [
        (1, []), (1, [{"action": "no", "ingredient": "tomatoes"}])]
    assert "line 1" in r["unchanged"]
    # only_count equal to the quantity just changes the whole line
    order.add_item("soft taco", quantity=2)
    order.update_item(3, protein="chicken", only_count=2)
    assert len(order.lines) == 3 and order.lines[2].protein == "chicken"


def test_bad_split_leaves_order_alone(order):
    order.add_item("crunchwrap supreme", quantity=2)
    with pytest.raises(OrderError):
        order.update_item(1, changes=[{"action": "no", "ingredient": "pickles"}], only_count=1)
    assert [l.quantity for l in order.lines] == [2]


def test_own_protein_is_not_a_swap(order):
    order.add_item("steak quesadilla", protein="steak")    # used to fail: "doesn't allow a protein swap"
    order.add_item("soft taco", protein="beef")             # beef is how it comes
    assert [l.protein for l in order.lines] == [None, None]
    with pytest.raises(OrderError):
        order.add_item("steak quesadilla", protein="beef")   # there's no beef quesadilla
    order.add_item("chalupa supreme", protein="beef")       # protein-choice items keep it explicit
    assert order.lines[-1].protein == "beef"


def test_protein_in_the_item_name(order):
    order.add_item("steak quesarito")
    order.add_item("chicken chalupa")
    assert [(l.item_id, l.protein) for l in order.lines] == [("quesarito", "steak"), ("chalupa_supreme", "chicken")]
    order.add_item("chicken quesadilla")  # a real menu item, not a protein swap
    assert order.lines[-1].item_id == "chicken_quesadilla" and order.lines[-1].protein is None


def test_same_item_again_merges(order):
    order.add_item("soft taco")
    r = order.add_item("soft taco")
    assert [(l.item_id, l.quantity) for l in order.lines] == [("soft_taco", 2)]
    assert r["line_number"] == 1
    order.add_item("soft taco", changes=[{"action": "no", "ingredient": "lettuce"}])  # different: own line
    assert len(order.lines) == 2


def test_protein_variant_items(order):
    order.add_item("steak quesadilla")
    r = order.update_item(1, protein="chicken")     # "switch that to a chicken quesadilla"
    assert order.lines[0].item_id == "chicken_quesadilla" and order.lines[0].protein is None
    assert "Chicken Quesadilla" in r["updated"]
    order.add_item("quesadilla", protein="steak")   # quesadilla = chicken quesadilla; with steak -> steak one
    assert order.lines[-1].item_id == "steak_quesadilla"
    with pytest.raises(OrderError):
        order.add_item("cheese quesadilla", protein="steak")


def test_only_count_needs_a_change(order):
    order.add_item("crunchwrap supreme", quantity=2)
    with pytest.raises(OrderError):
        order.update_item(1, only_count=1)
    assert [l.quantity for l in order.lines] == [2]


def test_only_count_with_just_a_quantity_is_a_quantity_change(order):
    order.add_item("crunchy taco", quantity=4)
    order.update_item(1, quantity=3, only_count=3)   # model sent both for "actually just three"
    assert [(l.item_id, l.quantity) for l in order.lines] == [("crunchy_taco", 3)]


# --- The model sometimes writes a tool call as text: never speak it, and still run it ---

from types import SimpleNamespace  # noqa: E402

from order_agent.agent import SpeechFilter  # noqa: E402

NACHO_REPLY = ('```json\n{\n  "action": "add_item",\n  "item": "nacho_fries",\n  "quantity": 1\n}\n```\n'
               'Got it, an order of Nacho Fries. Anything else for you?')


def stream_in_pieces(text, size=3):
    f = SpeechFilter()
    spoken = "".join(f.feed(text[i:i + size]) for i in range(0, len(text), size)) + f.flush()
    return spoken, f.tool_calls()


@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
def test_written_tool_call_is_not_spoken(size):
    spoken, calls = stream_in_pieces(NACHO_REPLY, size)
    assert spoken.strip() == "Got it, an order of Nacho Fries. Anything else for you?"
    assert calls == [("add_item", {"item": "nacho_fries", "quantity": 1})]


@pytest.mark.parametrize("text, call", [
    ('Sure! {"name": "add_item", "arguments": {"item": "Baja Blast"}} Anything else?',
     ("add_item", {"item": "Baja Blast"})),
    ('```tool_code\nadd_item(item="Crunchwrap Supreme", quantity=2)\n```Got it.',
     ("add_item", {"item": "Crunchwrap Supreme", "quantity": 2})),
])
def test_other_written_call_styles(text, call):
    spoken, calls = stream_in_pieces(text, 4)
    assert "{" not in spoken and "`" not in spoken and "add_item" not in spoken
    assert calls == [call]


def test_plain_speech_passes_through():
    text = "Your total comes to eleven forty-eight. Is that right?"
    assert stream_in_pieces(text, 5) == (text, [])


def test_unfinished_code_is_dropped():
    spoken, calls = stream_in_pieces('Okay. ```json\n{"action": "add_it', 4)
    assert spoken.strip() == "Okay." and calls == []


class FakeOllama:
    """Replays scripted model replies, streamed in small chunks, like ollama.Client.chat."""

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, **kwargs):
        text = self.replies.pop(0)
        return [SimpleNamespace(message=SimpleNamespace(content=text[i:i + 4], tool_calls=None))
                for i in range(0, len(text), 4)]


def test_agent_runs_written_call_and_says_only_words():
    from order_agent.ollama_agent import OllamaAgent
    agent = OllamaAgent(client=FakeOllama([NACHO_REPLY]), source="test")
    said = "".join(agent.respond("yeah, nacho fries"))
    assert "{" not in said and "`" not in said and "action" not in said
    assert "Nacho Fries" in said
    assert [l.name for l in agent.order.lines] == ["Nacho Fries"]


def test_agent_with_only_a_written_call_still_answers():
    from order_agent.ollama_agent import OllamaAgent
    agent = OllamaAgent(client=FakeOllama(['```json\n{"action": "add_item", "item": "nacho_fries"}\n```',
                                           "Anything else for you?"]), source="test")
    said = "".join(agent.respond("nacho fries"))
    assert "{" not in said and "`" not in said
    assert said.strip().endswith("Anything else for you?")
    assert [l.name for l in agent.order.lines] == ["Nacho Fries"]
