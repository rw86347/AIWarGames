#!/usr/bin/env python3
"""
mock_relay.py — Local in-memory HTTP relay speaking the exact shortMessage /d/ protocol.

Supports:
  POST   /d/<h1>/<h2>.bin         multipart/form-data (to=<md5>, file=<blob>)
  GET    /d/<mb1>/<mb2>.bin?wait= long-poll mailbox -> JSON list of blob paths
  GET    /d/<h1>/<h2>.bin         download blob bytes
  DELETE /d/<h1>/<h2>.bin         delete blob and remove from mailbox
  GET    /health                  returns {"status": "ok"}

Zero external dependencies (Python 3 stdlib only).
Usage:
  python3 mock_relay.py --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


def mailbox_path(md5: str) -> str:
    h = hashlib.sha256(("mb:" + md5.lower()).encode()).hexdigest()
    return "/d/" + h[0:16] + "/" + h[16:28] + ".bin"


def parse_multipart(content_type: str, body: bytes) -> dict[str, bytes]:
    m = re.search(r'boundary="?([^";\s]+)"?', content_type or "")
    if not m:
        return {}
    boundary = ("--" + m.group(1)).encode()
    fields: dict[str, bytes] = {}
    for chunk in body.split(boundary)[1:]:
        if chunk.startswith(b"--"):
            break
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        if chunk.endswith(b"\r\n"):
            chunk = chunk[:-2]
        sep = chunk.find(b"\r\n\r\n")
        if sep < 0:
            continue
        header_bytes = chunk[:sep].decode("utf-8", errors="replace")
        value = chunk[sep + 4:]
        nm = re.search(r'name="([^"]+)"', header_bytes)
        if nm:
            fields[nm.group(1)] = value
    return fields


class RelayState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.blobs: dict[str, bytes] = {}
        self.mailboxes: dict[str, list[str]] = {}  # mailbox_path -> [blob_paths]
        self.blob_owner: dict[str, str] = {}       # blob_path -> mailbox_path

    def store(self, path: str, to_md5: str, blob: bytes) -> None:
        mb = mailbox_path(to_md5)
        with self.cond:
            self.blobs[path] = blob
            self.blob_owner[path] = mb
            q = self.mailboxes.setdefault(mb, [])
            if path not in q:
                q.append(path)
            self.cond.notify_all()

    def poll_mailbox(self, mb: str, wait: float) -> list[str]:
        wait = max(0.0, min(float(wait), 1200.0))
        deadline = time.monotonic() + wait
        with self.cond:
            while True:
                items = list(self.mailboxes.get(mb, []))
                if items:
                    return items
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return []
                self.cond.wait(timeout=rem)

    def get_blob(self, path: str) -> bytes | None:
        with self.lock:
            return self.blobs.get(path)

    def delete_blob(self, path: str) -> None:
        with self.lock:
            self.blobs.pop(path, None)
            mb = self.blob_owner.pop(path, None)
            if mb and mb in self.mailboxes:
                try:
                    self.mailboxes[mb].remove(path)
                except ValueError:
                    pass


def make_handler(state: RelayState, quiet: bool = False):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if not quiet:
                super().log_message(fmt, *args)

        def _send(self, code: int, body: bytes, content_type: str = "application/octet-stream") -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            fields = parse_multipart(self.headers.get("Content-Type", ""), raw)
            to_md5 = fields.get("to", b"").decode("utf-8", errors="replace").strip().lower()
            blob = fields.get("file", b"")
            if not to_md5 or not blob:
                self._send(400, b'{"error":"missing to or file"}', "application/json")
                return
            state.store(parsed.path, to_md5, blob)
            self._send(200, b'{"ok":true}', "application/json")

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send(200, b'{"status":"ok"}', "application/json")
                return
            qs = parse_qs(parsed.query)
            if "wait" in qs:
                try:
                    wait = float(qs["wait"][0])
                except ValueError:
                    wait = 25.0
                paths = state.poll_mailbox(parsed.path, wait)
                self._send(200, json.dumps(paths).encode(), "application/json")
                return
            blob = state.get_blob(parsed.path)
            if blob is not None:
                self._send(200, blob, "application/octet-stream")
                return
            # Could be a mailbox poll without ?wait=
            with state.lock:
                if parsed.path in state.mailboxes:
                    self._send(200, json.dumps(state.mailboxes[parsed.path]).encode(), "application/json")
                    return
            self._send(404, b'{"error":"not found"}', "application/json")

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            state.delete_blob(parsed.path)
            self._send(200, b'{"ok":true}', "application/json")

    return Handler


def start_mock_relay(host: str = "127.0.0.1", port: int = 0, quiet: bool = True):
    """Start a background mock relay thread; returns (server, base_url, thread)."""
    state = RelayState()
    server = ThreadingHTTPServer((host, port), make_handler(state, quiet=quiet))
    actual_port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://{host}:{actual_port}", t


def main() -> None:
    ap = argparse.ArgumentParser(description="Local mock shortMessage relay for offline testing.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    state = RelayState()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, quiet=args.quiet))
    print(f"Mock shortMessage relay listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
