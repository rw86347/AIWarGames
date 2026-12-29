"""raceharness/1 UDP protocol - FROZEN.

DO NOT CHANGE THIS FILE. It defines the wire format shared by the GUI viewer
(the race server) and both ncurses driver clients. See PROTOCOL.md.

Every datagram is one UTF-8 JSON object with at least:
    {"proto": "raceharness/1", "v": 1, "type": "<message type>", ...}
"""
import base64
import json
import socket

PROTOCOL_NAME = "raceharness"
PROTOCOL_VERSION = 1
PROTO = "%s/%d" % (PROTOCOL_NAME, PROTOCOL_VERSION)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 47001

MAX_DATAGRAM = 60000

# Message types
HELLO = "hello"            # driver -> viewer : handshake request (includes driver name)
WELCOME = "welcome"        # viewer -> driver : handshake accepted, slot assigned + physics constants
REJECT = "reject"          # viewer -> driver : handshake refused (e.g. version mismatch)
HEARTBEAT = "heartbeat"    # driver -> viewer : periodic liveness ping required to unlock Start
OBS = "obs"                # viewer -> driver : observation (physics + race state) for this step
ACTION = "action"          # driver -> viewer : throttle, brake, steer
BYE = "bye"                # driver -> viewer : driver is leaving
CAM = "cam"                # viewer -> driver : one chunk of one camera JPEG

SLOTS = ("A", "B")

HEARTBEAT_INTERVAL = 0.30  # seconds between driver heartbeats
HEARTBEAT_TIMEOUT = 2.0    # seconds before viewer considers a driver offline

# Camera frames. JPEG bytes are split so each UDP datagram stays under a typical MTU.
CAM_IDS = ("front", "left", "right", "rear")
CAM_WIDTH = 160
CAM_HEIGHT = 120
CAM_CHUNK_RAW = 900        # raw JPEG bytes per chunk; base64 expands this to ~1200


def make(msg_type, **fields):
    msg = {"proto": PROTO, "v": PROTOCOL_VERSION, "type": msg_type}
    msg.update(fields)
    return msg


def encode(msg):
    return json.dumps(msg, separators=(",", ":")).encode("utf-8")


def decode(data):
    """Return a dict, or None if the datagram is not a JSON object."""
    try:
        obj = json.loads(data.decode("utf-8"))
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def version_problem(msg):
    """Return None if msg speaks this protocol version, else a human-readable reason."""
    proto = msg.get("proto")
    v = msg.get("v")
    if proto == PROTO and v == PROTOCOL_VERSION:
        return None
    return ("protocol version mismatch: peer speaks proto=%r v=%r, this program speaks %s (v=%d)"
            % (proto, v, PROTO, PROTOCOL_VERSION))


def open_socket(bind_host=None, bind_port=0, timeout=0.05):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if bind_host is not None:
        s.bind((bind_host, bind_port))
    s.settimeout(timeout)
    return s


def clamp(x, lo, hi):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return lo
    if x != x:  # NaN
        return lo
    return max(lo, min(hi, x))


def split_camera_chunks(jpeg_bytes, chunk_raw=CAM_CHUNK_RAW):
    if not jpeg_bytes:
        jpeg_bytes = b""
    parts = [jpeg_bytes[i:i + chunk_raw] for i in range(0, len(jpeg_bytes), chunk_raw)] or [b""]
    return [base64.b64encode(p).decode("ascii") for p in parts]


def join_camera_chunks(chunks):
    return b"".join(base64.b64decode(c.encode("ascii")) for c in chunks)

