"""Submitted orders and their kitchen status, for the order dashboard.

Orders are JSON files in orders/ (written by Order.submit, from any process: the voice
server or chat.py). The store re-reads that folder, so the dashboard sees orders from
both, and saves status changes back into the same files.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .order import ORDERS_DIR

STATUSES = ["new", "preparing", "ready", "completed", "cancelled"]
NEXT_STATUS = {"new": "preparing", "preparing": "ready", "ready": "completed"}


class OrderStore:
    def __init__(self, folder: Path = ORDERS_DIR):
        self.folder = folder
        self._lock = threading.Lock()
        self._orders: dict[str, dict] = {}
        self._mtimes: dict[str, float] = {}

    def refresh(self) -> tuple[list[dict], list[str]]:
        """Pick up new, changed and deleted order files. Returns (changed orders, removed ids)."""
        changed, removed = [], []
        with self._lock:
            present = {p.stem for p in self.folder.glob("*.json")} if self.folder.exists() else set()
            for oid in [oid for oid in self._orders if oid not in present]:
                del self._orders[oid]
                self._mtimes.pop(f"{oid}.json", None)
                removed.append(oid)
            for path in self.folder.glob("*.json") if self.folder.exists() else []:
                try:
                    mtime = path.stat().st_mtime
                    if self._mtimes.get(path.name) == mtime:
                        continue
                    record = _upgrade(json.loads(path.read_text()), mtime)
                except (OSError, ValueError):
                    continue  # half-written file; try again next time
                self._mtimes[path.name] = mtime
                if self._orders.get(record["order_id"]) != record:
                    self._orders[record["order_id"]] = record
                    changed.append(record)
        return changed, removed

    def all(self) -> list[dict]:
        with self._lock:
            return sorted(self._orders.values(), key=lambda o: o["created_ts"])

    def set_status(self, order_id: str, status: str) -> dict:
        if status not in STATUSES:
            raise ValueError(f"Unknown status '{status}'")
        with self._lock:
            record = self._orders.get(order_id)
            if record is None:
                raise KeyError(order_id)
            record["status"] = status
            record["status_times"][status] = time.time()
            path = self.folder / f"{order_id}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2))
            tmp.replace(path)  # atomic, so a reader never sees half a file
            self._mtimes[path.name] = path.stat().st_mtime
            return record


def _upgrade(record: dict, mtime: float) -> dict:
    """Older order files have no status fields; fill them in."""
    if "created_ts" not in record:
        try:
            record["created_ts"] = time.mktime(time.strptime(record["created_at"], "%Y-%m-%d %H:%M:%S"))
        except (KeyError, ValueError):
            record["created_ts"] = mtime
    record.setdefault("status", "new")
    record.setdefault("status_times", {"new": record["created_ts"]})
    return record
