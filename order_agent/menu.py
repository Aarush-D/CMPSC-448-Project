"""Load the menu and match what a customer said to real menu items."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

MENU_PATH = Path(__file__).resolve().parent.parent / "data" / "menu.json"


def _norm(text: str) -> str:
    text = text.lower().replace("&", "and")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class MenuItem:
    id: str
    name: str
    category: str
    price: float
    spoken: str
    ingredients: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    protein_swap: bool = False
    size_group: str | None = None
    required_choices: dict = field(default_factory=dict)
    choice_prices: dict = field(default_factory=dict)
    includes: list[str] = field(default_factory=list)
    choices: dict = field(default_factory=dict)
    ask_protein: list[str] = field(default_factory=list)  # protein the customer must pick (chalupa, ...)


class Menu:
    def __init__(self, path: Path = MENU_PATH):
        raw = json.loads(path.read_text())
        self.meta = raw["_meta"]
        self.modifiers = raw["modifier_groups"]
        self.greetings: list[str] = raw.get("greetings") or ["Hi, welcome! What can I get for you today?"]
        self.items: dict[str, MenuItem] = {}
        for cat in raw["categories"]:
            for it in cat["items"]:
                self.items[it["id"]] = MenuItem(
                    id=it["id"],
                    name=it["name"],
                    category=cat["id"],
                    price=it["price"],
                    spoken=it.get("spoken", it["name"]),
                    ingredients=it.get("ingredients", []),
                    aliases=it.get("aliases", []),
                    protein_swap=it.get("protein_swap", False),
                    size_group=it.get("size_group"),
                    required_choices=it.get("required_choices", {}),
                    choice_prices=it.get("choice_prices", {}),
                    includes=it.get("includes", []),
                    choices=it.get("choices", {}),
                    ask_protein=it.get("ask_protein", []),
                )
        # name/alias -> item id lookup
        self._lookup: dict[str, str] = {}
        for item in self.items.values():
            for key in [item.id.replace("_", " "), item.name, item.spoken, *item.aliases]:
                self._lookup.setdefault(_norm(key), item.id)

    # ---------- matching ----------
    def find(self, query: str) -> MenuItem | None:
        """Best single match for a spoken item name, or None."""
        q = _norm(query)
        if q in self._lookup:
            return self.items[self._lookup[q]]
        if q.replace(" ", "_") in self.items:
            return self.items[q.replace(" ", "_")]
        close = difflib.get_close_matches(q, self._lookup.keys(), n=1, cutoff=0.82)
        return self.items[self._lookup[close[0]]] if close else None

    def suggest(self, query: str, n: int = 3) -> list[MenuItem]:
        """Closest items when there is no confident match (for 'did you mean')."""
        q = _norm(query)
        keys = difflib.get_close_matches(q, self._lookup.keys(), n=n * 3, cutoff=0.5)
        # also catch substring hits like "chicken" -> chicken items
        keys += [k for k in self._lookup if q and q in k]
        seen, out = set(), []
        for k in keys:
            iid = self._lookup[k]
            if iid not in seen:
                seen.add(iid)
                out.append(self.items[iid])
        return out[:n]

    # ---------- drinks / sizes ----------
    @property
    def drink_sizes(self) -> dict:
        return self.modifiers["drink_size"]["options"]

    def default_drink_size(self) -> str:
        return next(k for k, v in self.drink_sizes.items() if v.get("default"))

    def normalize_size(self, size: str | None) -> str | None:
        if not size:
            return None
        s = _norm(size)
        for name, opt in self.drink_sizes.items():
            if s == name or s in opt.get("aliases", []):
                return name
        return None

    def fountain_drinks(self) -> list[MenuItem]:
        return [i for i in self.items.values() if i.size_group == "drink_size"]

    # ---------- prompt text ----------
    def as_prompt_text(self) -> str:
        """Compact menu listing the model reads in its system prompt."""
        lines = []
        by_cat: dict[str, list[MenuItem]] = {}
        for item in self.items.values():
            by_cat.setdefault(item.category, []).append(item)
        for cat, items in by_cat.items():
            lines.append(f"\n## {cat.replace('_', ' ').title()}")
            for i in items:
                say = f", say it as \"{i.spoken}\"" if i.spoken != i.name else ""
                bits = [f"- {i.name} (id: {i.id}{say}) ${i.price:.2f}"]
                if i.ingredients:
                    bits.append(f"  ingredients: {', '.join(i.ingredients)}")
                if i.ask_protein:
                    opts = " / ".join("black bean" if p == "black_beans" else p.replace("_", " ") for p in i.ask_protein)
                    bits.append(f"  ASK which protein if they didn't say: {opts}")
                elif i.protein_swap:
                    bits.append("  protein can be swapped only if the customer asks (don't ask about protein)")
                if i.size_group:
                    bits.append("  sizes: small / medium / large (+$0.30 / +$0.60 over small)")
                if i.required_choices:
                    bits.append(f"  must choose: {i.required_choices}")
                if i.includes:
                    inc = ", ".join(self.items[x].name for x in i.includes)
                    bits.append(f"  includes: {inc} + a medium fountain drink (customer picks)")
                lines.append("\n".join(bits))
        mods = self.modifiers
        lines.append("\n## Customizations")
        lines.append("- Ingredient changes: no / easy / extra / add. Extra or add costs $0.50 "
                     f"(overrides: {mods['ingredient_changes']['add_price_overrides']}). 'no' and 'easy' are free.")
        lines.append(f"- Protein swaps: {', '.join(mods['protein_swap']['options'])} "
                     "(chicken +$0.50, steak +$1.00).")
        lines.append("- Styles: fresco (free, swaps dairy for pico), supreme (+$0.70, adds sour cream and tomatoes), "
                     "vegetarian (free, black beans instead of meat).")
        lines.append(f"- Free sauce packets (for the whole order, use set_sauces): "
                     f"{', '.join(mods['sauce_packets']['options'])}.")
        return "\n".join(lines)
