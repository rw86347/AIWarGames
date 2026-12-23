
"""
shortmessage — reusable shortMessage client library.

Speaks the same wire protocol as cli/smg.py (which this is modelled on):

  Identity   RSA-4096, e=65537. md5 = MD5(SPKI DER of the public key).
             Public key shared as base64(SPKI DER). Stored as identity.json
             {"name","md5","pub","priv_pem"} (priv_pem = PKCS#8 PEM), the same
             file cli/smg.py and cli/smg_claude.py use.
  Encryption hybrid: random AES-256-GCM key encrypts the JSON payload; the key is
             RSA-OAEP(SHA-256, MGF1-SHA-256) wrapped to the recipient. Blob JSON:
             {"v":1,"ek":b64(rsa(aesKey)),"iv":b64(nonce12),"ct":b64(ct+tag16)}
  Relay      http://74.208.198.201, opaque /d/ namespace:
             POST   /d/<hex>/<hex>.bin   multipart to=<md5> file=<blob>
             GET    <mailbox>?wait=<s>   long poll, JSON array of blob paths
             GET    /d/<hex>/<hex>.bin   blob bytes
             DELETE /d/<hex>/<hex>.bin   drop a collected blob
             mailbox = "/d/" + h[0:16] + "/" + h[16:28] + ".bin",
             h = sha256("mb:" + md5)
  Contact QR JSON {"share":"contact","v":1,"contact":{"name","md5","pub"}}

Each app keeps its own identity folder, so several apps on one machine never
have to share ~/.smgcli. Only the Python standard library plus
cryptography are required; qrcode is needed only to make QR PNGs.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

__version__ = "0.1.0"
__all__ = [
    "ShortMessageClient", "Contact", "Message", "ShortMessageError",
    "DEFAULT_RELAY", "DEFAULT_WAIT", "RELAY_MAX_WAIT",
]

DEFAULT_RELAY = "http://74.208.198.201"
DEFAULT_WAIT = 25.0
# Checked on the live relay on 2026-12-19: /opt/relay/prototype-server/server.py
# has LONGPOLL_DEFAULT = 25 and LONGPOLL_MAX = 1200, and nginx allows 1260 s for /d/.
RELAY_MAX_WAIT = 1200.0

CONTROL_KINDS = ("avatar", "avatar-request", "contact-request", "contact-info")


class ShortMessageError(Exception):
    """Any library error (bad identity, relay failure, unknown contact...)."""


# ---------------------------------------------------------------- helpers
def _b64e(b: bytes) -> str:
    return base64.b64encode(b).decode()


def _b64d(s: str) -> bytes:
    return base64.b64decode(s)


def _load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def _save_json(path, obj, private=False):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if private else 0o644)
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


_OAEP = padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),
                     algorithm=hashes.SHA256(), label=None)


def _md5_matches(pub_b64: str, md5: str) -> bool:
    try:
        return hashlib.md5(_b64d(pub_b64)).hexdigest().lower() == (md5 or "").lower()
    except Exception:
        return False


def mailbox_path(md5: str) -> str:
    h = hashlib.sha256(("mb:" + md5).encode()).hexdigest()
    return "/d/" + h[0:16] + "/" + h[16:28] + ".bin"


def _random_blob_path() -> str:
    h1 = hashlib.sha256(os.urandom(16)).hexdigest()[:16]
    h2 = uuid.uuid4().hex[:12]
    return "/d/" + h1 + "/" + h2 + ".bin"


# ---------------------------------------------------------------- data
@dataclass
class Contact:
    md5: str
    name: str = ""
    pub: str = ""


@dataclass
class Message:
    """One decrypted incoming payload."""
    sender: str                 # sender md5 ("from")
    sender_name: str
    text: str
    kind: str | None            # None for a normal chat message
    mid: str | None
    ts: float | None
    gid: str | None = None      # set for group messages
    gname: str | None = None
    path: str = ""              # relay blob path it came from
    raw: dict = field(default_factory=dict)

    @property
    def is_group(self) -> bool:
        return bool(self.gid)

    @property
    def is_control(self) -> bool:
        return self.kind in CONTROL_KINDS or self.kind == "recall"


# ---------------------------------------------------------------- client
class ShortMessageClient:
    """A shortMessage identity plus its contacts, able to send and long-poll.

    Use the constructors instead of calling this directly:
      ShortMessageClient.register(name, identity_dir)   new identity (or reuse one there)
      ShortMessageClient.load(path)                     existing identity folder or file
      ShortMessageClient.open(path, name=...)           load if present, else register
    """

    def __init__(self, identity_dir: str, ident: dict, relay: str = DEFAULT_RELAY,
                 created: bool = False):
        self.identity_dir = identity_dir
        self.identity_path = os.path.join(identity_dir, "identity.json")
        self.state_path = os.path.join(identity_dir, "state.json")
        self.relay = relay.rstrip("/")
        self.created = created          # True if this call generated the key
        self._ident = ident
        try:
            self._priv = serialization.load_pem_private_key(
                ident["priv_pem"].encode(), password=None)
        except Exception as e:
            raise ShortMessageError("cannot load private key: %s" % e) from e
        self._lock = threading.RLock()

    # ---- identity ------------------------------------------------------
    @staticmethod
    def _expand(p: str) -> str:
        return os.path.abspath(os.path.expanduser(str(p)))

    @classmethod
    def register(cls, name: str, identity_dir: str, relay: str = DEFAULT_RELAY,
                 reuse: bool = True) -> "ShortMessageClient":
        """Register this app: create a new RSA-4096 identity in identity_dir.

        If identity_dir already holds an identity.json and reuse is True
        (default), that identity is loaded unchanged instead of replaced, so an
        app can call register() on every start and keep the same id. With
        reuse=False an existing identity raises ShortMessageError.
        """
        d = cls._expand(identity_dir)
        idp = os.path.join(d, "identity.json")
        if os.path.exists(idp):
            if reuse:
                return cls.load(d, relay=relay)
            raise ShortMessageError("identity already exists: " + idp)
        priv = rsa.generate_private_key(public_exponent=65537, key_size=4096)
        spki = priv.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        ident = {
            "name": name,
            "md5": hashlib.md5(spki).hexdigest(),
            "pub": _b64e(spki),
            "priv_pem": priv.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption()).decode(),
        }
        os.makedirs(d, exist_ok=True)
        _save_json(idp, ident, private=True)
        return cls(d, ident, relay=relay, created=True)

    @classmethod
    def load(cls, path: str, relay: str = DEFAULT_RELAY) -> "ShortMessageClient":
        """Use an existing identity: path is an identity folder (holding
        identity.json, e.g. ~/.smgcli or ~/.smgclaude) or an identity.json file.
        The file is only read, never rewritten."""
        p = cls._expand(path)
        if os.path.isdir(p):
            d, idp = p, os.path.join(p, "identity.json")
        else:
            d, idp = os.path.dirname(p), p
        ident = _load_json(idp, None)
        if not isinstance(ident, dict) or not all(k in ident for k in ("md5", "pub", "priv_pem")):
            raise ShortMessageError("no usable identity at " + idp)
        ident.setdefault("name", "")
        return cls(d, ident, relay=relay, created=False)

    @classmethod
    def open(cls, path: str, name: str | None = None,
             relay: str = DEFAULT_RELAY) -> "ShortMessageClient":
        """Load the identity at path if it exists, otherwise register a new one
        there under name (path must then be a folder)."""
        p = cls._expand(path)
        idp = os.path.join(p, "identity.json") if (os.path.isdir(p) or not p.endswith(".json")) else p
        if os.path.exists(idp):
            return cls.load(p, relay=relay)
        if name is None:
            raise ShortMessageError("no identity there and no name given to register one")
        return cls.register(name, p, relay=relay)

    @property
    def name(self) -> str:
        return self._ident.get("name", "")

    @property
    def md5(self) -> str:
        return self._ident["md5"]

    @property
    def pub(self) -> str:
        return self._ident["pub"]

    # ---- QR ------------------------------------------------------------
    def qr_payload(self) -> str:
        """The contact QR payload string, identical to cli/smg.py qr."""
        env = {"share": "contact", "v": 1,
               "contact": {"name": self.name, "md5": self.md5, "pub": self.pub}}
        return json.dumps(env, separators=(",", ":"))

    def qr_png_bytes(self) -> bytes:
        """The contact QR code as PNG bytes (needs the qrcode package)."""
        import io
        import qrcode
        qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_L, border=2)
        qr.add_data(self.qr_payload())
        qr.make(fit=True)
        buf = io.BytesIO()
        qr.make_image(fill_color="black", back_color="white").save(buf, format="PNG")
        return buf.getvalue()

    def qr_png(self, path: str | None = None) -> str:
        """Write the contact QR PNG (default <identity_dir>/contact_qr.png).
        Returns the path written."""
        path = self._expand(path) if path else os.path.join(self.identity_dir, "contact_qr.png")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(self.qr_png_bytes())
        return path

    # ---- state / contacts ---------------------------------------------
    def _state(self) -> dict:
        s = _load_json(self.state_path, {})
        if not isinstance(s, dict):
            s = {}
        s.setdefault("groups", {})
        s.setdefault("contacts", {})
        s.setdefault("seen", [])
        return s

    @property
    def contacts(self) -> dict:
        with self._lock:
            s = self._state()
        return {m: Contact(m, c.get("name", ""), c.get("pub", ""))
                for m, c in s["contacts"].items()}

    def add_contact(self, contact, name: str = "", pub: str = "") -> Contact:
        """Add or update a contact. contact may be a Contact, an md5 string
        (then give name and pub), a QR payload string, or a dict with
        name/md5/pub (or the QR envelope)."""
        if isinstance(contact, Contact):
            c = contact
        elif isinstance(contact, dict):
            d = contact.get("contact", contact)
            c = Contact(d.get("md5", ""), d.get("name", ""), d.get("pub", ""))
        elif isinstance(contact, str) and contact.lstrip().startswith("{"):
            try:
                d = json.loads(contact)
            except Exception as e:
                raise ShortMessageError("bad contact QR payload: %s" % e) from e
            d = d.get("contact", d) if isinstance(d, dict) else {}
            c = Contact(d.get("md5", ""), d.get("name", ""), d.get("pub", ""))
        else:
            c = Contact(str(contact), name, pub)
        c.md5 = (c.md5 or "").lower()
        if not c.pub or not _md5_matches(c.pub, c.md5):
            raise ShortMessageError("contact public key does not match its md5")
        with self._lock:
            s = self._state()
            s["contacts"][c.md5] = {"name": c.name, "pub": c.pub}
            _save_json(self.state_path, s)
        return c

    # ---- crypto --------------------------------------------------------
    @staticmethod
    def _encrypt(payload: dict, recipient_pub_b64: str) -> bytes:
        pub = serialization.load_der_public_key(_b64d(recipient_pub_b64))
        aes_key = os.urandom(32)
        nonce = os.urandom(12)
        ct = AESGCM(aes_key).encrypt(nonce, json.dumps(payload).encode(), None)
        ek = pub.encrypt(aes_key, _OAEP)
        blob = {"v": 1, "ek": _b64e(ek), "iv": _b64e(nonce), "ct": _b64e(ct)}
        return json.dumps(blob).encode()

    def _decrypt(self, blob_bytes: bytes):
        try:
            obj = json.loads(blob_bytes)
            aes_key = self._priv.decrypt(_b64d(obj["ek"]), _OAEP)
            pt = AESGCM(aes_key).decrypt(_b64d(obj["iv"]), _b64d(obj["ct"]), None)
            return json.loads(pt)
        except Exception:
            return None

    # ---- relay ---------------------------------------------------------
    def _get(self, path: str, timeout: float) -> bytes:
        with urllib.request.urlopen(self.relay + path, timeout=timeout) as r:
            return r.read()

    def _mailbox(self, wait: float) -> list:
        """One mailbox read. wait<=0: immediate GET. Otherwise long poll."""
        mp = mailbox_path(self.md5)
        if wait <= 0:
            url, timeout = self.relay + mp, 20
        else:
            url = self.relay + mp + "?wait=%d" % int(round(wait))
            timeout = wait + 30
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                data = json.loads(r.read())
                return data if isinstance(data, list) else []
        except urllib.error.HTTPError as e:
            if e.code == 404:      # relay: mailbox never seen / nothing waiting
                return []
            raise ShortMessageError("relay HTTP %d" % e.code) from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ShortMessageError("relay unreachable: %s" % e) from e
        except ValueError as e:
            raise ShortMessageError("bad relay reply: %s" % e) from e

    def _delete(self, path: str) -> None:
        req = urllib.request.Request(self.relay + path, method="DELETE")
        try:
            urllib.request.urlopen(req, timeout=20).close()
        except Exception:
            pass

    def _post_blob(self, to_md5: str, blob: bytes, timeout: float = 30) -> bool:
        boundary = "----smgcli" + uuid.uuid4().hex
        parts = [("--" + boundary + "\r\nContent-Disposition: form-data; name=\"to\"\r\n\r\n" + to_md5 + "\r\n").encode()]
        parts.append(("--" + boundary + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"m.bin\"\r\n").encode())
        parts.append(b"Content-Type: application/octet-stream\r\n\r\n")
        parts.append(blob)
        parts.append(("\r\n--" + boundary + "--\r\n").encode())
        req = urllib.request.Request(self.relay + _random_blob_path(), data=b"".join(parts),
                                     headers={"Content-Type": "multipart/form-data; boundary=" + boundary},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status == 200
        except urllib.error.HTTPError as e:
            raise ShortMessageError("relay refused send: HTTP %d" % e.code) from e
        except (urllib.error.URLError, OSError) as e:
            raise ShortMessageError("relay unreachable: %s" % e) from e

    # ---- send ----------------------------------------------------------
    def _payload(self, text: str) -> dict:
        return {
            "v": 1, "from": self.md5, "name": self.name, "pub": self.pub,
            "text": text, "image": None, "avatar": None, "audio": None, "dur": None,
            "mid": uuid.uuid4().hex, "kind": None, "ts": time.time(),
            "gid": None, "gname": None, "members": None, "ask": None,
        }

    def send_text(self, to, text: str) -> str:
        """Send a 1:1 text. to is a contact md5 (must be known), a Contact,
        or a contact QR payload string / dict (learned and saved first).
        Returns the message id (mid)."""
        if isinstance(to, Contact):
            c = to
            if c.md5 not in self.contacts:
                self.add_contact(c)
        elif isinstance(to, dict) or (isinstance(to, str) and to.lstrip().startswith("{")):
            c = self.add_contact(to)
        else:
            md5 = str(to).lower()
            known = self.contacts.get(md5)
            if not known:
                raise ShortMessageError("unknown contact %s; add it first (QR payload or md5+pub)" % md5)
            c = known
        if not c.pub:
            raise ShortMessageError("no public key for " + c.md5)
        payload = self._payload(text)
        if not self._post_blob(c.md5, self._encrypt(payload, c.pub)):
            raise ShortMessageError("send failed")
        return payload["mid"]

    # ---- receive -------------------------------------------------------
    def _collect(self, paths: list, ack: bool) -> list:
        out = []
        with self._lock:
            state = self._state()
            seen = set(state["seen"])
            done = []
            for path in paths:
                if path in seen:
                    continue
                try:
                    blob = self._get(path, 20)
                except Exception:
                    continue          # leave it queued; try again next poll
                payload = self._decrypt(blob)
                seen.add(path)
                done.append(path)
                if payload is None:
                    continue
                self._learn(payload, state)
                out.append(Message(
                    sender=payload.get("from", ""), sender_name=payload.get("name", "?"),
                    text=payload.get("text") or "", kind=payload.get("kind"),
                    mid=payload.get("mid"), ts=payload.get("ts"),
                    gid=payload.get("gid"), gname=payload.get("gname"),
                    path=path, raw=payload))
            state["seen"] = list(seen)[-2000:]
            _save_json(self.state_path, state)
        if ack:
            for path in done:
                self._delete(path)
        return out

    @staticmethod
    def _learn(p: dict, state: dict) -> None:
        frm, name, pub = p.get("from", ""), p.get("name", "?"), p.get("pub")
        if pub and frm and _md5_matches(pub, frm):
            state["contacts"][frm] = {"name": name, "pub": pub}
        gid = p.get("gid")
        if gid:
            g = state["groups"].setdefault(gid, {"name": p.get("gname", "Group"), "members": {}})
            if p.get("gname"):
                g["name"] = p["gname"]
            for m in p.get("members", []) or []:
                if not isinstance(m, dict):
                    continue
                if m.get("pub") and _md5_matches(m["pub"], m.get("md5", "")):
                    g["members"][m["md5"]] = {"name": m.get("name", ""), "pub": m["pub"]}
                else:
                    g["members"].setdefault(m.get("md5", ""), {"name": m.get("name", ""), "pub": m.get("pub", "")})

    def poll(self, wait: float = DEFAULT_WAIT, ack: bool = True) -> list:
        """One receive. wait > 0 long-polls: the relay holds the request up to
        wait seconds (capped by the relay at 1200) and answers as soon as a
        message is queued. wait = 0 checks immediately. Returns the messages
        received, [] if the hold expired empty. Collected blobs are deleted
        from the relay unless ack=False. Control messages (avatar,
        contact-request, recall...) are returned too; check is_control."""
        wait = max(0.0, float(wait))
        paths = self._mailbox(wait)
        return self._collect(paths, ack) if paths else []

    def listen(self, wait: float = RELAY_MAX_WAIT, ack: bool = True,
               stop=None, on_error=None, include_control: bool = False,
               retry_delay: float = 5.0):
        """Generator that yields incoming messages forever, long polling with
        wait seconds per hold. An empty hold simply starts the next one; a
        relay error is passed to on_error(exc) (if given) and retried after
        retry_delay seconds. Set stop (threading.Event) to end."""
        while not (stop and stop.is_set()):
            try:
                msgs = self.poll(wait=wait, ack=ack)
            except ShortMessageError as e:
                if on_error:
                    on_error(e)
                if stop:
                    if stop.wait(retry_delay):
                        break
                else:
                    time.sleep(retry_delay)
                continue
            for m in msgs:
                if include_control or not m.is_control:
                    yield m
