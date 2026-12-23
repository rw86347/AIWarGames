"""
protocol.py — chessduel/1 JSON-over-shortMSG protocol and match runner.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from typing import Callable

from .rules import BLACK, START_FEN, WHITE, ChessBoard, GameStatus

PROTO_VERSION = "chessduel/1"

MoveChooser = Callable[[ChessBoard], str | None]
EventCallback = Callable[[str, ChessBoard, str], None]


@dataclass
class ChessDuelResult:
    game_id: str
    white_md5: str
    black_md5: str
    my_color: int
    result: str
    reason: str
    plies_played: int
    final_fen: str


def encode_message(msg_type: str, game_id: str, **fields) -> str:
    payload = {"proto": PROTO_VERSION, "game_id": game_id, "type": msg_type}
    payload.update(fields)
    return json.dumps(payload, separators=(",", ":"))


def decode_message(text: str) -> dict | None:
    """Decode a chessduel/1 message, returning None for any non-chess text."""
    s = (text or "").lstrip()
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    if obj.get("proto") != PROTO_VERSION:
        return None
    if not isinstance(obj.get("game_id"), str) or not isinstance(obj.get("type"), str):
        return None
    return obj


def fen_core_equal(fen_a: str, fen_b: str) -> bool:
    """Compare first 4 FEN fields (pieces, side, castling, en passant)."""
    pa = fen_a.strip().split()[:4]
    pb = fen_b.strip().split()[:4]
    return len(pa) == 4 and pa == pb


class ChessDuelSession:
    """Runs a verified chessduel/1 match over any ShortMsgTransport or MockShortMsgTransport."""

    def __init__(
        self,
        transport,
        choose_move: MoveChooser,
        *,
        poll_wait: float | None = None,
        max_plies: int = 0,
        verbose: bool = False,
        on_event: EventCallback | None = None,
    ) -> None:
        self.transport = transport
        self.choose_move = choose_move
        self.poll_wait = poll_wait
        self.max_plies = max_plies
        self.verbose = verbose
        self.on_event = on_event

    def _emit(self, event: str, board: ChessBoard, detail: str = "") -> None:
        if self.on_event:
            self.on_event(event, board, detail)
        if self.verbose:
            suffix = f": {detail}" if detail else ""
            print(f"[chessduel] {event}{suffix}", flush=True)

    def _send(self, peer_md5: str, msg_type: str, game_id: str, **fields) -> None:
        self.transport.send_text(peer_md5, encode_message(msg_type, game_id, **fields))

    def host_game(
        self,
        opponent_md5: str,
        *,
        game_id: str | None = None,
        host_color: str = "white",
        start_fen: str = START_FEN,
        time_control: str = "none",
    ) -> ChessDuelResult:
        gid = game_id or f"g-{int(time.time())}"
        peer = opponent_md5.lower()
        board = ChessBoard(start_fen)

        self._send(
            peer,
            "challenge",
            gid,
            host_color=host_color,
            fen=start_fen,
            time_control=time_control,
        )
        self._emit("challenge_sent", board, gid)

        white_md5 = black_md5 = ""
        while not white_md5:
            for msg in self.transport.poll(self.poll_wait):
                if msg.is_control or msg.sender.lower() != peer:
                    continue
                d = decode_message(msg.text)
                if not d or d["game_id"] != gid or d["type"] != "accept":
                    continue
                white_md5 = str(d.get("white", "")).lower()
                black_md5 = str(d.get("black", "")).lower()
                break

        my_color = WHITE if white_md5 == self.transport.md5.lower() else BLACK
        self._emit("match_started", board, "white" if my_color == WHITE else "black")
        return self._play_loop(board, gid, peer, white_md5, black_md5, my_color)

    def accept_game(
        self,
        opponent_md5: str | None = None,
        *,
        game_id: str | None = None,
    ) -> ChessDuelResult:
        filter_peer = opponent_md5.lower() if opponent_md5 else None
        peer = ""
        gid = ""
        board = ChessBoard()
        white_md5 = black_md5 = ""
        my_color = BLACK

        while not gid:
            for msg in self.transport.poll(self.poll_wait):
                if msg.is_control:
                    continue
                if filter_peer and msg.sender.lower() != filter_peer:
                    continue
                d = decode_message(msg.text)
                if not d or d["type"] != "challenge":
                    continue
                if game_id and d["game_id"] != game_id:
                    continue

                gid = d["game_id"]
                peer = msg.sender.lower()
                start_fen = d.get("fen") or START_FEN
                board = ChessBoard(start_fen)

                hc = str(d.get("host_color", "white")).lower()
                if hc == "black":
                    host_is_white = False
                elif hc == "random":
                    host_is_white = bool(random.getrandbits(1))
                else:
                    host_is_white = True

                my_md5 = self.transport.md5.lower()
                if host_is_white:
                    white_md5, black_md5, my_color = peer, my_md5, BLACK
                else:
                    white_md5, black_md5, my_color = my_md5, peer, WHITE

                self._send(peer, "accept", gid, white=white_md5, black=black_md5)
                break

        self._emit("match_started", board, "white" if my_color == WHITE else "black")
        return self._play_loop(board, gid, peer, white_md5, black_md5, my_color)

    def _play_loop(
        self,
        board: ChessBoard,
        gid: str,
        peer: str,
        white_md5: str,
        black_md5: str,
        my_color: int,
    ) -> ChessDuelResult:
        result = "*"
        reason = ""

        while True:
            st = board.status()
            if st != GameStatus.ONGOING:
                result = board.result()
                reason = st.value
                break

            if self.max_plies > 0 and board.ply >= self.max_plies:
                result = "1/2-1/2"
                reason = "max_plies"
                self._send(peer, "gameover", gid, result=result, reason="fifty_move")
                break

            if board.side == my_color:
                uci = self.choose_move(board.copy())
                if not uci:
                    self._send(peer, "resign", gid)
                    result = "0-1" if my_color == WHITE else "1-0"
                    reason = "resign"
                    self._emit("resign", board, result)
                    break

                try:
                    board.apply_uci(uci)
                except ValueError:
                    result = "0-1" if my_color == WHITE else "1-0"
                    reason = "illegal_move"
                    self._send(peer, "gameover", gid, result=result, reason=reason)
                    break

                fen = board.to_fen()
                self._send(peer, "move", gid, ply=board.ply, uci=uci.strip().lower(), fen=fen)
                self._emit("move_sent", board, uci.strip().lower())

                post = board.status()
                if post != GameStatus.ONGOING:
                    result = board.result()
                    reason = post.value
                    self._send(peer, "gameover", gid, result=result, reason=reason)
                    self._emit("gameover", board, reason)
                    break
            else:
                got_turn = False
                done = False
                while not got_turn and not done:
                    for msg in self.transport.poll(self.poll_wait):
                        if msg.is_control or msg.sender.lower() != peer:
                            continue
                        d = decode_message(msg.text)
                        if not d or d["game_id"] != gid:
                            continue
                        mtype = d["type"]
                        if mtype == "move":
                            ply = d.get("ply")
                            uci = str(d.get("uci", ""))
                            remote_fen = str(d.get("fen", ""))
                            if isinstance(ply, int) and ply <= board.ply:
                                continue
                            if ply != board.ply + 1:
                                result = "1-0" if my_color == WHITE else "0-1"
                                reason = "illegal_move"
                                self._send(peer, "gameover", gid, result=result, reason=reason)
                                done = True
                                break
                            try:
                                board.apply_uci(uci)
                            except ValueError:
                                result = "1-0" if my_color == WHITE else "0-1"
                                reason = "illegal_move"
                                self._send(peer, "gameover", gid, result=result, reason=reason)
                                self._emit("illegal_move", board, uci)
                                done = True
                                break
                            if remote_fen and not fen_core_equal(board.to_fen(), remote_fen):
                                result = "1-0" if my_color == WHITE else "0-1"
                                reason = "illegal_move"
                                self._send(peer, "gameover", gid, result=result, reason=reason)
                                self._emit("fen_desync", board, remote_fen)
                                done = True
                                break
                            self._emit("move_recv", board, uci)
                            got_turn = True
                            break
                        elif mtype == "resign":
                            result = "1-0" if my_color == WHITE else "0-1"
                            reason = "resign"
                            self._emit("opponent_resigned", board, result)
                            done = True
                            break
                        elif mtype == "gameover":
                            result = str(d.get("result", "1/2-1/2"))
                            reason = str(d.get("reason", "gameover"))
                            self._emit("gameover", board, reason)
                            done = True
                            break
                if done:
                    break

        return ChessDuelResult(
            game_id=gid,
            white_md5=white_md5,
            black_md5=black_md5,
            my_color=my_color,
            result=result,
            reason=reason,
            plies_played=board.ply,
            final_fen=board.to_fen(),
        )
