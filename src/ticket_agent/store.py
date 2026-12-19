"""SQLite store for the mock shop: customers, orders, tickets and everything the agent changes."""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from typing import Any

from .paths import STORE_JSON

SCHEMA = """
CREATE TABLE customers (id TEXT PRIMARY KEY, name TEXT, email TEXT, tier TEXT);
CREATE TABLE orders (
  id TEXT PRIMARY KEY, customer_id TEXT, status TEXT, carrier TEXT, eta TEXT, delivered_on TEXT,
  final_sale INTEGER, item TEXT, total REAL, refunded REAL DEFAULT 0
);
CREATE TABLE tickets (
  id TEXT PRIMARY KEY, customer_id TEXT, subject TEXT, body TEXT, status TEXT DEFAULT 'open', resolution TEXT
);
CREATE TABLE replies (id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, body TEXT, sources TEXT);
CREATE TABLE refunds (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, order_id TEXT, amount REAL, reason TEXT
);
CREATE TABLE escalations (id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, priority TEXT, summary TEXT);
CREATE TABLE approvals (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, tool TEXT, args TEXT, status TEXT,
  decided_by TEXT, note TEXT
);
CREATE TABLE memory (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, note TEXT, ticket_id TEXT);
CREATE TABLE audit (id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, event TEXT, detail TEXT);
CREATE TABLE spans (id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, data TEXT);
"""


class Store:
    def __init__(self, path: str = ":memory:", seed: dict[str, Any] | None = None):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        fresh = not self.db.execute("SELECT name FROM sqlite_master WHERE name='customers'").fetchone()
        if fresh:
            self.db.executescript(SCHEMA)
            self._seed(seed or json.loads(STORE_JSON.read_text()))
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
        meta = {r["k"]: r["v"] for r in self.db.execute("SELECT * FROM meta")}
        if fresh:
            for k in ("today", "return_window_days", "return_fee"):
                self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (k, str(self._seed_meta[k])))
            self.db.commit()
            meta = {r["k"]: r["v"] for r in self.db.execute("SELECT * FROM meta")}
        self.today = date.fromisoformat(meta["today"])
        self.window_days = int(meta["return_window_days"])
        self.fee = float(meta["return_fee"])

    def _seed(self, seed: dict[str, Any]) -> None:
        self._seed_meta = {k: seed[k] for k in ("today", "return_window_days", "return_fee")}
        for cid, c in seed["customers"].items():
            self.db.execute("INSERT INTO customers VALUES (?,?,?,?)", (cid, c["name"], c["email"], c["tier"]))
        for oid, o in seed["orders"].items():
            self.db.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    oid,
                    o["customer_id"],
                    o["status"],
                    o["carrier"],
                    o["eta"],
                    o["delivered_on"],
                    int(o["final_sale"]),
                    o["item"],
                    o["total"],
                    o.get("refunded", 0.0),
                ),
            )
        self.db.commit()

    # reads -----------------------------------------------------------------------------------------------------
    def _one(self, sql: str, *args: Any) -> dict[str, Any] | None:
        row = self.db.execute(sql, args).fetchone()
        return dict(row) if row else None

    def _all(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.execute(sql, args)]

    def customer(self, cid: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM customers WHERE id=?", cid)

    def order(self, oid: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM orders WHERE id=?", oid.upper())
        if row:
            row["final_sale"] = bool(row["final_sale"])
        return row

    def orders_for(self, cid: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM orders WHERE customer_id=? ORDER BY id", cid)

    def ticket(self, tid: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM tickets WHERE id=?", tid)

    def memories(self, cid: str) -> list[dict[str, Any]]:
        return self._all("SELECT note, ticket_id FROM memory WHERE customer_id=? ORDER BY id", cid)

    def past_tickets(self, cid: str, exclude: str) -> list[dict[str, Any]]:
        return self._all(
            "SELECT id, subject, status, resolution FROM tickets WHERE customer_id=? AND id<>? AND status<>'open'",
            cid,
            exclude,
        )

    def table(self, name: str, ticket_id: str | None = None) -> list[dict[str, Any]]:
        assert name in {"replies", "refunds", "escalations", "approvals", "memory", "audit"}
        if ticket_id is None:
            return self._all(f"SELECT * FROM {name} ORDER BY id")  # noqa: S608 - name is whitelisted above
        return self._all(f"SELECT * FROM {name} WHERE ticket_id=? ORDER BY id", ticket_id)  # noqa: S608

    # writes ----------------------------------------------------------------------------------------------------
    def _w(self, sql: str, *args: Any) -> int:
        cur = self.db.execute(sql, args)
        self.db.commit()
        return cur.lastrowid or 0

    def add_ticket(self, tid: str, cid: str, subject: str, body: str) -> None:
        self._w("INSERT OR REPLACE INTO tickets (id, customer_id, subject, body) VALUES (?,?,?,?)", tid, cid, subject, body)

    def set_status(self, tid: str, status: str, resolution: str = "") -> None:
        self._w("UPDATE tickets SET status=?, resolution=? WHERE id=?", status, resolution, tid)

    def add_reply(self, tid: str, body: str, sources: list[str]) -> int:
        return self._w("INSERT INTO replies (ticket_id, body, sources) VALUES (?,?,?)", tid, body, json.dumps(sources))

    def add_refund(self, tid: str, oid: str, amount: float, reason: str) -> int:
        self._w("UPDATE orders SET refunded = refunded + ? WHERE id=?", amount, oid)
        return self._w("INSERT INTO refunds (ticket_id, order_id, amount, reason) VALUES (?,?,?,?)", tid, oid, amount, reason)

    def add_escalation(self, tid: str, priority: str, summary: str) -> int:
        return self._w("INSERT INTO escalations (ticket_id, priority, summary) VALUES (?,?,?)", tid, priority, summary)

    def add_memory(self, cid: str, note: str, tid: str) -> int:
        return self._w("INSERT INTO memory (customer_id, note, ticket_id) VALUES (?,?,?)", cid, note, tid)

    def add_approval(self, tid: str, tool: str, args: dict[str, Any], status: str, by: str = "", note: str = "") -> int:
        return self._w(
            "INSERT INTO approvals (ticket_id, tool, args, status, decided_by, note) VALUES (?,?,?,?,?,?)",
            tid,
            tool,
            json.dumps(args, sort_keys=True),
            status,
            by,
            note,
        )

    def log(self, tid: str, event: str, detail: Any) -> None:
        self._w("INSERT INTO audit (ticket_id, event, detail) VALUES (?,?,?)", tid, event, json.dumps(detail, default=str))

    def add_span(self, tid: str, span: dict[str, Any]) -> None:
        self._w("INSERT INTO spans (ticket_id, data) VALUES (?,?)", tid, json.dumps(span, default=str))

    def spans(self, tid: str) -> list[dict[str, Any]]:
        return [json.loads(r["data"]) for r in self.db.execute("SELECT data FROM spans WHERE ticket_id=? ORDER BY id", (tid,))]

    def close(self) -> None:
        self.db.close()
