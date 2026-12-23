"""
shortmsg.py — Transport abstraction for Chess Duel over Rodger Wilson's shortMessage.

Includes:
  - ShortMsgTransport: real RSA-4096 + AES-256-GCM encrypted shortMessage client
    (reads SHORTMSG_RELAY, SHORTMSG_ID_DIR, SHORTMSG_NAME, SHORTMSG_WAIT from env).
  - MockShortMsgHub / MockShortMsgTransport: zero-dependency in-memory transport
    for instant offline testing and unit tests.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass


@dataclass
class IncomingMessage:
    sender: str
    sender_name: str
    text: str
    mid: str = ""
    ts: float = 0.0
    is_control: bool = False


class ShortMsgTransport:
    """Real encrypted shortMessage client backed by _shortmessage_core.ShortMessageClient."""

    def __init__(
        self,
        identity_dir: str | None = None,
        name: str | None = None,
        relay: str | None = None,
        poll_wait: float | None = None,
    ) -> None:
        try:
            from ._shortmessage_core import DEFAULT_RELAY, DEFAULT_WAIT, ShortMessageClient
        except ImportError as exc:
            raise RuntimeError(
                "Real encrypted shortMessage requires the 'cryptography' package "
                "(pip install cryptography). For offline tests, use MockShortMsgTransport."
            ) from exc

        id_dir = identity_dir or os.environ.get("SHORTMSG_ID_DIR") or "./shortmsg_identity"
        disp_name = name or os.environ.get("SHORTMSG_NAME") or "ChessDuelPlayer"
        relay_url = relay or os.environ.get("SHORTMSG_RELAY") or DEFAULT_RELAY
        if poll_wait is None:
            env_w = os.environ.get("SHORTMSG_WAIT", "")
            poll_wait = float(env_w) if env_w else DEFAULT_WAIT

        self.poll_wait = float(poll_wait)
        self._client = ShortMessageClient.open(id_dir, name=disp_name, relay=relay_url)

    @property
    def md5(self) -> str:
        return self._client.md5

    @property
    def name(self) -> str:
        return self._client.name

    @property
    def relay(self) -> str:
        return self._client.relay

    def qr_payload(self) -> str:
        return self._client.qr_payload()

    def add_contact_qr(self, qr_payload: str) -> str:
        c = self._client.add_contact(qr_payload)
        return c.md5

    def send_text(self, to_md5: str, text: str) -> str:
        return self._client.send_text(to_md5, text)

    def poll(self, wait: float | None = None) -> list[IncomingMessage]:
        w = self.poll_wait if wait is None else float(wait)
        msgs = self._client.poll(wait=w)
        return [
            IncomingMessage(
                sender=m.sender,
                sender_name=m.sender_name,
                text=m.text,
                mid=m.mid or "",
                ts=float(m.ts or 0.0),
                is_control=m.is_control,
            )
            for m in msgs
        ]


class MockShortMsgHub:
    """In-memory router for MockShortMsgTransport peers (stdlib only)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inboxes: dict[str, queue.Queue[IncomingMessage]] = {}

    def register(self, md5: str) -> queue.Queue[IncomingMessage]:
        with self._lock:
            q: queue.Queue[IncomingMessage] = queue.Queue()
            self._inboxes[md5.lower()] = q
            return q

    def deliver(self, to_md5: str, msg: IncomingMessage) -> None:
        with self._lock:
            q = self._inboxes.get(to_md5.lower())
        if q is None:
            raise ValueError(f"Unknown mock peer md5: {to_md5}")
        q.put(msg)


class MockShortMsgTransport:
    """Drop-in in-memory replacement for ShortMsgTransport (zero external dependencies)."""

    def __init__(self, hub: MockShortMsgHub, name: str = "MockPlayer", md5: str | None = None) -> None:
        self._hub = hub
        self.name = name
        self.md5 = (md5 or uuid.uuid4().hex).lower()
        self.poll_wait = 1.0
        self._inbox = hub.register(self.md5)

    def qr_payload(self) -> str:
        return json.dumps({
            "share": "contact",
            "v": 1,
            "contact": {"name": self.name, "md5": self.md5, "pub": "mock"},
        })

    def add_contact_qr(self, qr_payload: str) -> str:
        obj = json.loads(qr_payload)
        return obj["contact"]["md5"].lower()

    def send_text(self, to_md5: str, text: str) -> str:
        mid = uuid.uuid4().hex
        self._hub.deliver(
            to_md5,
            IncomingMessage(
                sender=self.md5,
                sender_name=self.name,
                text=text,
                mid=mid,
                ts=time.time(),
            ),
        )
        return mid

    def poll(self, wait: float | None = None) -> list[IncomingMessage]:
        w = self.poll_wait if wait is None else float(wait)
        out: list[IncomingMessage] = []
        try:
            first = self._inbox.get(timeout=max(0.0, w))
            out.append(first)
        except queue.Empty:
            return out
        while True:
            try:
                out.append(self._inbox.get_nowait())
            except queue.Empty:
                break
        return out
