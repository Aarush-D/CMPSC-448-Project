"""Save every conversation, so we can look back at what worked and what didn't.

Each conversation is one JSON file in conversations/<date>/, with every customer line,
every AI line (and whether the customer cut it off), every order-system call, timings,
and how it ended (sent to the kitchen, or the customer left). scripts/review_conversations.py
reads these files to find patterns and write lessons for the AI.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

CONVERSATIONS_DIR = Path(__file__).resolve().parent.parent / "conversations"


class ConversationLog:
    def __init__(self, source: str = "voice"):
        self.id = uuid.uuid4().hex[:8]
        self.source = source  # "voice" (browser) or "chat" (typed)
        self.started = time.time()
        self.events: list[dict] = []
        self.path: Path | None = None

    def add(self, kind: str, **data) -> dict:
        event = {"t": round(time.time() - self.started, 2), "type": kind, **data}
        self.events.append(event)
        return event

    @property
    def has_customer(self) -> bool:
        return any(e["type"] == "customer" for e in self.events)

    def save(self, order, folder: Path | None = None) -> Path | None:
        """Write (or rewrite) this conversation's file. Skips conversations where nobody spoke."""
        if not self.has_customer:
            return None
        if self.path is None:
            day = time.strftime("%Y-%m-%d", time.localtime(self.started))
            stamp = time.strftime("%H%M%S", time.localtime(self.started))
            self.path = (folder or CONVERSATIONS_DIR) / day / f"{stamp}-{self.id}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        submitted = order.submitted
        record = {
            "id": self.id,
            "source": self.source,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started)),
            "duration_s": round(time.time() - self.started, 1),
            "outcome": "submitted" if submitted else "abandoned",
            "order_number": submitted.get("order_number") if submitted else None,
            "customer_in_a_rush": order.skip_extras,
            "wants_drink": order.wants_drink,
            "round_up": order.round_up,
            "sauces": order.sauce_packets,
            "final_order": order.summary(),
            "events": self.events,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        tmp.replace(self.path)
        return self.path
