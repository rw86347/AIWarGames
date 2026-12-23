"""
chess_duel — Shareable Chess Rules + shortMSG Match Protocol (chessduel/1).

Quick start:
    from chess_duel import ChessBoard, ChessDuelSession, ShortMsgTransport, MockShortMsgTransport
"""
from .rules import (
    START_FEN,
    WHITE,
    BLACK,
    ChessBoard,
    ChessMove,
    GameStatus,
)
from .shortmsg import (
    IncomingMessage,
    MockShortMsgHub,
    MockShortMsgTransport,
    ShortMsgTransport,
)
from .protocol import (
    PROTO_VERSION,
    ChessDuelResult,
    ChessDuelSession,
    decode_message,
    encode_message,
    fen_core_equal,
)

__all__ = [
    "START_FEN",
    "WHITE",
    "BLACK",
    "ChessBoard",
    "ChessMove",
    "GameStatus",
    "IncomingMessage",
    "MockShortMsgHub",
    "MockShortMsgTransport",
    "ShortMsgTransport",
    "PROTO_VERSION",
    "ChessDuelResult",
    "ChessDuelSession",
    "decode_message",
    "encode_message",
    "fen_core_equal",
]
