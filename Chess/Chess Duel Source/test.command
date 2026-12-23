#!/bin/zsh
set -eu
cd "$(dirname "$0")"

KIT_C="../chess_duel_kit/c"
OBJ_DIR="$(mktemp -d /tmp/chessduel_test.XXXXXX)"
RELAY_PID=""
cleanup() {
    if [[ -n "$RELAY_PID" ]]; then kill "$RELAY_PID" 2>/dev/null || true; fi
    rm -rf "$OBJ_DIR"
}
trap cleanup EXIT

CC="clang"
CFLAGS=(-std=c11 -O2 -Wall -Wextra -Wno-deprecated-declarations -target arm64-apple-macos13.0 -I"$KIT_C" -I"$KIT_C/shortmessage" -I"$KIT_C/third_party" -I.)

$CC "${CFLAGS[@]}" -c "$KIT_C/chess_rules.c" -o "$OBJ_DIR/chess_rules.o"
$CC "${CFLAGS[@]}" -c "$KIT_C/shortmsg_client.c" -o "$OBJ_DIR/shortmsg_client.o"
$CC "${CFLAGS[@]}" -c "$KIT_C/chess_duel.c" -o "$OBJ_DIR/chess_duel.o"
$CC "${CFLAGS[@]}" -Wno-unused-function -Wno-unused-parameter -c "$KIT_C/shortmessage/shortmessage.c" -o "$OBJ_DIR/shortmessage.o"
$CC "${CFLAGS[@]}" -Wno-unused-parameter -c "$KIT_C/third_party/qrcodegen.c" -o "$OBJ_DIR/qrcodegen.o"
$CC "${CFLAGS[@]}" -c ChessDuelShim.c -o "$OBJ_DIR/ChessDuelShim.o"

ar rcs "$OBJ_DIR/libchessduel_test.a" \
    "$OBJ_DIR/chess_rules.o" \
    "$OBJ_DIR/shortmsg_client.o" \
    "$OBJ_DIR/chess_duel.o" \
    "$OBJ_DIR/shortmessage.o" \
    "$OBJ_DIR/qrcodegen.o" \
    "$OBJ_DIR/ChessDuelShim.o"

swiftc -target arm64-apple-macos13.0 \
    -O \
    -import-objc-header ChessDuelBridge.h \
    -I "$KIT_C" -I "$KIT_C/shortmessage" -I "$KIT_C/third_party" -I . \
    ChessEngine.swift QRHelper.swift Transports.swift GameController.swift Tests.swift \
    "$OBJ_DIR/libchessduel_test.a" \
    -framework Security -framework CoreFoundation -framework Network -framework CoreImage -framework Vision -lm \
    -o "$OBJ_DIR/ChessDuelTests"

PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
python3 ../chess_duel_kit/mock_relay.py --port "$PORT" >/dev/null 2>&1 &
RELAY_PID=$!
sleep 0.4

SHORTMSG_TEST_RELAY="http://127.0.0.1:$PORT" "$OBJ_DIR/ChessDuelTests"

