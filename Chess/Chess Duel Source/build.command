#!/bin/zsh
set -eu
cd "$(dirname "$0")"

KIT_C="../chess_duel_kit/c"
APP="../Chess Duel.app"
OBJ_DIR="$(mktemp -d /tmp/chessduel_build.XXXXXX)"
trap 'rm -rf "$OBJ_DIR"' EXIT

CC="clang"
CFLAGS=(-std=c11 -O2 -Wall -Wextra -Wno-deprecated-declarations -target arm64-apple-macos13.0 -I"$KIT_C" -I"$KIT_C/shortmessage" -I"$KIT_C/third_party" -I.)

echo "Compiling unmodified chess_duel_kit C sources..."
$CC "${CFLAGS[@]}" -c "$KIT_C/chess_rules.c" -o "$OBJ_DIR/chess_rules.o"
$CC "${CFLAGS[@]}" -c "$KIT_C/shortmsg_client.c" -o "$OBJ_DIR/shortmsg_client.o"
$CC "${CFLAGS[@]}" -c "$KIT_C/chess_duel.c" -o "$OBJ_DIR/chess_duel.o"
$CC "${CFLAGS[@]}" -Wno-unused-function -Wno-unused-parameter -c "$KIT_C/shortmessage/shortmessage.c" -o "$OBJ_DIR/shortmessage.o"
$CC "${CFLAGS[@]}" -Wno-unused-parameter -c "$KIT_C/third_party/qrcodegen.c" -o "$OBJ_DIR/qrcodegen.o"
$CC "${CFLAGS[@]}" -c ChessDuelShim.c -o "$OBJ_DIR/ChessDuelShim.o"

ar rcs "$OBJ_DIR/libchessduel_app.a" \
    "$OBJ_DIR/chess_rules.o" \
    "$OBJ_DIR/shortmsg_client.o" \
    "$OBJ_DIR/chess_duel.o" \
    "$OBJ_DIR/shortmessage.o" \
    "$OBJ_DIR/qrcodegen.o" \
    "$OBJ_DIR/ChessDuelShim.o"

if [[ -f "AppIcon.png" ]]; then
    echo "Generating AppIcon.icns from AppIcon.png..."
    ICONSET="$OBJ_DIR/AppIcon.iconset"
    mkdir -p "$ICONSET"
    for sz in 16 32 128 256 512; do
        sips -z $sz $sz AppIcon.png --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null
        dbl=$((sz * 2))
        sips -z $dbl $dbl AppIcon.png --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null
    done
    iconutil -c icns "$ICONSET" -o "AppIcon.icns"
fi

echo "Building Chess Duel.app..."
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp Info.plist "$APP/Contents/"
rm -f "$APP/Contents/Resources/ChessDuel.icns"
cp AppIcon.icns "$APP/Contents/Resources/"

swiftc -target arm64-apple-macos13.0 \
    -O \
    -import-objc-header ChessDuelBridge.h \
    -I "$KIT_C" -I "$KIT_C/shortmessage" -I "$KIT_C/third_party" -I . \
    ChessEngine.swift QRHelper.swift ChessPieces.swift Transports.swift GameController.swift SplashView.swift App.swift \
    "$OBJ_DIR/libchessduel_app.a" \
    -framework Security -framework CoreFoundation -framework Network -framework CoreImage -framework Vision -lm \
    -o "$APP/Contents/MacOS/ChessDuel"

# Clear Finder/file-provider xattrs before ad-hoc signing
xattr -d com.apple.FinderInfo "$APP" 2>/dev/null || true
xattr -cr "$APP" 2>/dev/null || true
codesign --force --sign - "$APP"
codesign --verify --strict "$APP"
echo "Built and signed: $APP"

