#!/bin/zsh
set -eu
cd "$(dirname "$0")"
app="../Grid Duel Peer.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp Info.plist "$app/Contents/"
cp Grid.icns "$app/Contents/Resources/"
swiftc -target arm64-apple-macos13.0 Game.swift App.swift -o "$app/Contents/MacOS/GridDuel"
# Finder/file-provider metadata on the Desktop bundle can make codesign fail with
# "resource fork, Finder information, or similar detritus not allowed".
xattr -d com.apple.FinderInfo "$app" 2>/dev/null || true
xattr -cr "$app" 2>/dev/null || true
codesign --force --sign - "$app"
codesign --verify --strict "$app"
