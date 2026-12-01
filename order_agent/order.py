"""Order state lives here, in code, so totals are always right.

The AI never does math or remembers the order itself; it calls these
functions (as tools) and reads back what they return.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .menu import Menu, MenuItem, _norm

ORDERS_DIR = Path(__file__).resolve().parent.parent / "orders"
TAX_RATE = 0.0825  # demo sales tax; change for your area


class OrderError(Exception):
    """A problem the AI should fix by asking the customer (wrong item, bad size...)."""


@dataclass
class LineItem:
    item_id: str
    name: str
    spoken: str
    quantity: int
    unit_price: float
    size: str | None = None
    protein: str | None = None
    style: str | None = None
    changes: list[dict] = field(default_factory=list)  # [{"action": "no", "ingredient": "tomatoes"}]
    choice: str | None = None  # power bowl protein, or combo drink
    sauces: list[str] = field(default_factory=list)
    notes: str | None = None

    @property
    def total(self) -> float:
        return round(self.unit_price * self.quantity, 2)

    def describe(self) -> str:
        """Natural spoken description, e.g. 'two Crunchwrap Supremes with chicken, no tomatoes'."""
        parts = []
        if self.size:
            parts.append(self.size)
        parts.append(self.spoken)
        desc = " ".join(parts)
        extras = []
        if self.protein:
            extras.append(f"with {self.protein.replace('_', ' ')}")
        if self.style:
            extras.append(f"{self.style} style")
        if self.choice:
            extras.append(f"with {self.choice.replace('_', ' ')}")
        for c in self.changes:
            extras.append(f"{c['action']} {c['ingredient']}")
        if self.sauces:
            extras.append(f"{', '.join(self.sauces)} sauce")
        if self.notes:
            extras.append(self.notes)
        if extras:
            desc += ", " + ", ".join(extras)
        return f"{self.quantity} x {desc}" if self.quantity > 1 else desc


class Order:
    def __init__(self, menu: Menu):
        self.menu = menu
        self.lines: list[LineItem] = []
        self.submitted: dict | None = None
        # End-of-order script. None = not asked yet.
        self.drink_offered = False                 # did we ask "would you like to add a drink?"
        self.wants_drink: bool | None = None       # their answer
        self.round_up: bool | None = None          # round up for the Live Más Foundation?
        self.sauce_packets: dict[str, int] | None = None  # {"fire": 2}; {} = said no sauces
        self.skip_extras = False  # customer is in a rush: skip the round-up and sauce questions

    # ---------- helpers ----------
    def _resolve_item(self, item: str) -> MenuItem:
        found = self.menu.find(item)
        if found:
            return found
        split = self._split_protein(item)
        if split:
            return split[0]
        options = [m.name for m in self.menu.suggest(item)]
        if options:
            raise OrderError(f"'{item}' isn't on the menu. Closest matches: {', '.join(options)}. "
                             "Ask the customer which one they meant.")
        raise OrderError(f"'{item}' isn't on the menu. Let the customer know and offer something similar.")

    def _split_protein(self, item: str) -> tuple[MenuItem, str] | None:
        """'steak quesarito' -> (Quesarito, 'steak'), when the name only matches without the protein word."""
        words = _norm(item).split()
        opts = self.menu.modifiers["protein_swap"]["options"]
        for n in (2, 1):
            head, rest = " ".join(words[:n]), " ".join(words[n:])
            protein = next((k for k, v in opts.items()
                            if head == k.replace("_", " ") or head in v.get("aliases", [])), None)
            if protein and rest:
                mi = self.menu.find(rest)
                if mi and (mi.protein_swap or mi.ask_protein):
                    return mi, protein
        return None

    def _protein_variant(self, mi: MenuItem, protein: str | None) -> tuple[MenuItem, str | None]:
        """Items that can't swap protein but come in other versions: Steak Quesadilla + chicken ->
        Chicken Quesadilla. Anything else is returned unchanged (and validated as usual)."""
        if not protein or mi.protein_swap or mi.ask_protein:
            return mi, protein
        opts = self.menu.modifiers["protein_swap"]["options"]
        p = _norm(protein)
        want = next((k for k, v in opts.items() if p in (k, k.replace("_", " ")) or p in v.get("aliases", [])), None)
        words = _norm(mi.name).split()
        for i, w in enumerate(words):
            if w in opts and want and w != want:
                name = " ".join(words[:i] + [want.replace("_", " ")] + words[i + 1:])
                iid = self.menu._lookup.get(name)
                if iid:
                    return self.menu.items[iid], None
        return mi, protein

    def _line(self, line_number: int) -> LineItem:
        if not 1 <= line_number <= len(self.lines):
            raise OrderError(f"There is no line {line_number}. The order has {len(self.lines)} line(s).")
        return self.lines[line_number - 1]

    def _price_and_validate(self, mi: MenuItem, size, protein, style, changes, choice) -> tuple[float, dict]:
        mods = self.menu.modifiers
        price = mi.price
        clean: dict = {"size": None, "protein": None, "style": None, "changes": [], "choice": None}

        # Models often send a bowl's required protein as a "protein swap"; treat it as the choice.
        if mi.required_choices and protein and not choice:
            choice, protein = protein, None

        # size (fountain drinks only)
        if mi.size_group:
            s = self.menu.normalize_size(size) if size else self.menu.default_drink_size()
            if not s:
                raise OrderError(f"Unknown size '{size}'. Sizes are small, medium, or large.")
            price += self.menu.drink_sizes[s]["price_delta"]
            clean["size"] = s
        elif size:
            raise OrderError(f"{mi.name} doesn't come in sizes.")

        # Items that come in several proteins (chalupa...): the customer has to pick one.
        if mi.ask_protein and not protein:
            opts = ", ".join("black bean" if p == "black_beans" else p.replace("_", " ") for p in mi.ask_protein)
            raise OrderError(f"{mi.name} comes with a choice of protein: {opts}. "
                             "Ask the customer which one they'd like.")

        # protein swap
        if protein:
            p = _norm(protein).replace(" ", "_")
            opts = mods["protein_swap"]["options"]
            match = next((k for k, v in opts.items()
                          if p == k or _norm(protein) in v.get("aliases", [])), None)
            if not match:
                raise OrderError(f"Unknown protein '{protein}'. Options: {', '.join(opts)}.")
            have_ing = {_norm(x) for x in mi.ingredients}
            own = match in have_ing or any(a in have_ing for a in opts[match].get("aliases", []))
            if own and not mi.ask_protein:
                pass  # "a steak quesadilla with steak", "a beef soft taco": that's how it comes, not a swap
            elif not (mi.protein_swap or mi.ask_protein):
                raise OrderError(f"{mi.name} doesn't allow a protein swap.")
            else:
                price += opts[match]["price"]
                clean["protein"] = match

        # style
        if style:
            st = _norm(style).replace(" style", "").replace("make it ", "")
            opts = mods["style"]["options"]
            if st not in opts:
                raise OrderError(f"Unknown style '{style}'. Options: {', '.join(opts)}.")
            price += opts[st]["price"]
            clean["style"] = st

        # required choice (e.g. Power Menu Bowl protein) or combo drink
        if mi.required_choices:
            key, allowed = next(iter(mi.required_choices.items()))
            if not choice:
                raise OrderError(f"{mi.name} needs a {key} choice: {', '.join(allowed)}. Ask the customer.")
            c = _norm(choice)
            if c not in allowed:
                raise OrderError(f"'{choice}' isn't an option for {mi.name}. Options: {', '.join(allowed)}.")
            price += mi.choice_prices.get(c, 0.0)
            clean["choice"] = c
        elif mi.choices:
            if not choice:
                drinks = ", ".join(d.spoken for d in self.menu.fountain_drinks())
                raise OrderError(f"{mi.name} comes with a medium drink. Ask which one: {drinks}.")
            d = self.menu.find(choice)
            if not d or d.size_group != "drink_size":
                drinks = ", ".join(x.spoken for x in self.menu.fountain_drinks())
                raise OrderError(f"'{choice}' can't be the combo drink. Options: {drinks}.")
            clean["choice"] = d.spoken
        elif choice:
            raise OrderError(f"{mi.name} has no choices to make.")

        # ingredient changes
        ing = mods["ingredient_changes"]
        have = {_norm(x) for x in mi.ingredients}
        for ch in changes or []:
            action = _norm(ch.get("action", ""))
            for name, spec in ing["actions"].items():
                if action in spec.get("aliases", []):
                    action = name
            ingredient = _norm(ch.get("ingredient", ""))
            if action not in ing["actions"]:
                raise OrderError(f"Unknown change '{ch.get('action')}'. Use no, easy, extra, or add.")
            if not ingredient:
                raise OrderError("An ingredient change is missing the ingredient.")
            if action in ("no", "easy", "extra") and ingredient not in have:
                raise OrderError(f"{mi.name} doesn't have {ingredient}. Its ingredients are: "
                                 f"{', '.join(mi.ingredients) or 'none listed'}.")
            if action == "add" and ingredient in have:
                action = "extra"
            if action in ("extra", "add"):
                price += ing["add_price_overrides"].get(ingredient, ing["actions"][action]["price"])
            clean["changes"].append({"action": action, "ingredient": ingredient})

        return round(price, 2), clean

    # ---------- tools ----------
    def add_item(self, item: str, quantity: int = 1, size: str | None = None, protein: str | None = None,
                 style: str | None = None, changes: list[dict] | None = None, choice: str | None = None,
                 sauces: list[str] | None = None, notes: str | None = None) -> dict:
        if self.submitted:
            raise OrderError("This order was already submitted.")
        if not isinstance(quantity, int) or not 1 <= quantity <= 50:
            raise OrderError("Quantity must be between 1 and 50.")
        mi = self._resolve_item(item)
        if not protein and not self.menu.find(item):
            split = self._split_protein(item)
            protein = split[1] if split else None
        mi, protein = self._protein_variant(mi, protein)
        unit, clean = self._price_and_validate(mi, size, protein, style, changes, choice)
        sauce_opts = self.menu.modifiers["sauce_packets"]["options"]
        bad = [s for s in sauces or [] if _norm(s) not in sauce_opts]
        if bad:
            raise OrderError(f"Unknown sauce {bad}. Sauces: {', '.join(sauce_opts)}.")
        line = LineItem(item_id=mi.id, name=mi.name, spoken=mi.spoken, quantity=quantity, unit_price=unit,
                        sauces=[_norm(s) for s in sauces or []], notes=notes, **clean)
        # "a soft taco ... and another soft taco": one line of two, not two lines the kitchen has to add up.
        same = next((l for l in self.lines if dataclasses.replace(l, quantity=quantity) == line), None)
        if same and same.quantity + quantity <= 50:
            same.quantity += quantity
            return {"added": line.describe(), "now": same.describe(),
                    "line_number": self.lines.index(same) + 1, "order_subtotal": self.subtotal}
        self.lines.append(line)
        if self.drink_offered and self.wants_drink is None and mi.category in ("drinks", "combos"):
            self.wants_drink = True  # they answered the drink offer by just naming a drink
        return {"added": line.describe(), "line_number": len(self.lines),
                "line_total": line.total, "order_subtotal": self.subtotal}

    def update_item(self, line_number: int, quantity: int | None = None, size: str | None = None,
                    protein: str | None = None, style: str | None = None, changes: list[dict] | None = None,
                    choice: str | None = None, sauces: list[str] | None = None, notes: str | None = None,
                    only_count: int | None = None) -> dict:
        """Replace the given fields on an existing line (others stay the same).

        only_count splits the line first: "two crunchwraps, only one with no tomatoes" changes one of
        them and leaves the other as it was.
        """
        if self.submitted:
            raise OrderError("This order was already submitted.")
        old = self._line(line_number)
        nothing_else = all(v is None for v in (size, protein, style, changes, choice, sauces, notes))
        if only_count is not None and nothing_else and quantity is not None:
            only_count = None  # "actually just three": a plain quantity change, not a split
        if only_count is not None and only_count < old.quantity:
            if only_count < 1:
                raise OrderError("only_count must be at least 1.")
            if nothing_else:
                raise OrderError("only_count needs the change to make too, e.g. changes=[{action: 'no', "
                                 "ingredient: 'tomatoes'}] with only_count 1.")
            if quantity is not None:
                raise OrderError("Use either quantity or only_count, not both.")
            # Check the change is valid before splitting, so a bad change leaves the order untouched.
            mi = self.menu.items[old.item_id]
            self._price_and_validate(mi, size or old.size, protein or old.protein, style or old.style,
                                     changes if changes is not None else old.changes, choice or old.choice)
            twin = copy.deepcopy(old)
            old.quantity -= only_count
            twin.quantity = only_count
            self.lines.insert(line_number, twin)
            result = self.update_item(line_number + 1, size=size, protein=protein, style=style, changes=changes,
                                      choice=choice, sauces=sauces, notes=notes)
            result["unchanged"] = f"line {line_number}: {old.describe()}"
            result["note"] = "Split into two lines; later line numbers shifted down by 1."
            return result
        new_changes = changes if changes is not None else old.changes
        mi = self.menu.items[old.item_id]
        variant, protein = self._protein_variant(mi, protein)
        if variant is not mi:  # "switch that to a chicken quesadilla"
            self._price_and_validate(variant, size or old.size, None, style or old.style, new_changes,
                                     choice or old.choice)
            mi = variant
            old.item_id, old.name, old.spoken = mi.id, mi.name, mi.spoken
        unit, clean = self._price_and_validate(
            mi, size or old.size, protein or old.protein, style or old.style, new_changes, choice or old.choice)
        old.unit_price = unit
        old.size, old.protein, old.style = clean["size"], clean["protein"], clean["style"]
        old.changes, old.choice = clean["changes"], clean["choice"]
        if quantity is not None:
            if not 1 <= quantity <= 50:
                raise OrderError("Quantity must be between 1 and 50.")
            old.quantity = quantity
        if sauces is not None:
            old.sauces = [_norm(s) for s in sauces]
        if notes is not None:
            old.notes = notes
        return {"updated": old.describe(), "line_number": line_number, "order_subtotal": self.subtotal}

    def remove_item(self, line_number: int) -> dict:
        line = self._line(line_number)
        self.lines.remove(line)
        return {"removed": line.describe(), "order_subtotal": self.subtotal,
                "note": "Line numbers after this one shifted down by 1."}

    @property
    def subtotal(self) -> float:
        return round(sum(l.total for l in self.lines), 2)

    @property
    def _before_round_up(self) -> float:
        return round(self.subtotal + round(self.subtotal * TAX_RATE, 2), 2)

    def _round_up_amount(self) -> float:
        total = self._before_round_up
        return round(math.ceil(total - 1e-9) - total, 2)

    def summary(self) -> dict:
        tax = round(self.subtotal * TAX_RATE, 2)
        round_up = self._round_up_amount() if self.round_up else 0.0
        return {
            "lines": [{"line_number": i + 1, "item": l.describe(), "price": l.total}
                      for i, l in enumerate(self.lines)],
            "sauces": self.sauce_packets or {},
            "subtotal": self.subtotal,
            "tax": tax,
            "round_up": round_up,
            "total": round(self.subtotal + tax + round_up, 2),
        }

    @property
    def has_drink(self) -> bool:
        """A fountain drink, freeze, water, or a combo (combos come with a drink)."""
        return any(self.menu.items[l.item_id].category in ("drinks", "combos") for l in self.lines)

    def next_step(self) -> str:
        """What the AI should do next once the customer is done ordering (the drive-thru script)."""
        if not self.lines:
            return "Nothing has been ordered yet. Ask what they'd like."
        if not self.has_drink and not self.skip_extras:
            if self.wants_drink is None:
                self.drink_offered = True
                return ("They don't have a drink. Ask if they'd like to add one, like a Baja Blast. "
                        "Then call answer_drink_offer with their answer.")
            if self.wants_drink:
                return "They want a drink: ask which one (and the size if they didn't say), then add_item it."
        if self.round_up is None and not self.skip_extras:
            rounded = math.ceil(self._before_round_up - 1e-9)
            return (f"Ask if they'd like to round up their total to ${rounded} for the Live Más Foundation. "
                    "Then call set_round_up with their answer.")
        if self.sauce_packets is None and not self.skip_extras:
            return ("Ask if they'd like any sauces: mild, hot, fire, or diablo. "
                    "Then call set_sauces (an empty list if they don't want any).")
        items = "; ".join(l.describe() for l in self.lines)
        sauces = ", ".join(f"{n} {k}" for k, n in (self.sauce_packets or {}).items())
        return (f"Read back exactly these items and nothing else: {items}"
                + (f"; sauces: {sauces}" if sauces else "") + f". Total: ${self.summary()['total']:.2f}. "
                "Read the whole order back: each item with its changes, any sauces, and the total "
                "(including the round-up if they chose it). Ask if that's all correct. When they confirm, "
                "call submit_order. If they want a change, make it, then read back again.")

    def checkout(self, customer_in_a_rush: bool = False) -> dict:
        """The get_order_summary tool: the order plus the next script step."""
        if customer_in_a_rush:
            self.skip_extras = True
        return self.summary() | {"next_step": self.next_step()}

    def answer_drink_offer(self, wants_drink: bool) -> dict:
        if not isinstance(wants_drink, bool):
            raise OrderError("wants_drink must be true or false.")
        self.wants_drink = wants_drink
        return {"has_drink": self.has_drink, "next_step": self.next_step()}

    def set_round_up(self, round_up: bool) -> dict:
        if not isinstance(round_up, bool):
            raise OrderError("round_up must be true or false.")
        self.round_up = round_up
        result = self.summary()
        if round_up and result["round_up"] == 0:
            result["note"] = "The total was already a whole dollar, so there was nothing to round up."
        return result | {"next_step": self.next_step()}

    def set_sauces(self, sauces: list[dict] | None = None) -> dict:
        """Sauce packets for the whole order. An empty list means they don't want any."""
        opts = self.menu.modifiers["sauce_packets"]["options"]
        packets: dict[str, int] = {}
        for s in sauces or []:
            name = _norm(str(s.get("sauce", ""))).replace(" sauce", "")
            if name not in opts:
                raise OrderError(f"Unknown sauce '{s.get('sauce')}'. Sauces: {', '.join(opts)}.")
            qty = s.get("quantity", 1)
            if not isinstance(qty, int) or not 1 <= qty <= 20:
                raise OrderError("Sauce quantity must be between 1 and 20.")
            packets[name] = packets.get(name, 0) + qty
        self.sauce_packets = packets
        return self.summary() | {"next_step": self.next_step()}

    def submit(self, order_type: str = "drive_thru", customer_name: str | None = None) -> dict:
        if not self.lines:
            raise OrderError("The order is empty. Nothing to submit.")
        if self.submitted:
            raise OrderError("This order was already submitted.")
        if order_type not in ("pickup", "drive_thru", "dine_in"):
            raise OrderError("order_type must be pickup, drive_thru, or dine_in.")
        now = time.time()
        record = {
            "order_id": uuid.uuid4().hex[:6].upper(),
            "order_number": _next_order_number(now),  # what the kitchen screen shows, e.g. 101
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "created_ts": now,
            "status": "new",  # new -> preparing -> ready -> completed (see order_agent/store.py)
            "status_times": {"new": now},
            "customer_name": (customer_name or "").strip()[:60] or None,
            "order_type": order_type,
            "items": [asdict(l) | {"line_total": l.total} for l in self.lines],
            **{k: v for k, v in self.summary().items() if k != "lines"},
        }
        ORDERS_DIR.mkdir(exist_ok=True)
        (ORDERS_DIR / f"{record['order_id']}.json").write_text(json.dumps(record, indent=2))
        self.submitted = record
        return {"order_number": record["order_number"], "total": record["total"], "status": "sent to kitchen",
                "next_step": "Thank them, tell them their total, and ask them to pull forward to the window."}


def _next_order_number(now: float) -> int:
    """Order numbers start at 101 each day, like a real kitchen screen."""
    today = time.strftime("%Y-%m-%d", time.localtime(now))
    numbers = [100]
    for path in ORDERS_DIR.glob("*.json") if ORDERS_DIR.exists() else []:
        try:
            rec = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if str(rec.get("created_at", "")).startswith(today) and isinstance(rec.get("order_number"), int):
            numbers.append(rec["order_number"])
    return max(numbers) + 1
