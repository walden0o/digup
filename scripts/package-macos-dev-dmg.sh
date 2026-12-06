#!/bin/bash
# Builds an unsigned development/test DMG from build.noindex/DigUp.app. This is not the release path: scripts/release.sh
# signs and notarizes with Developer ID credentials. MACOS_ARCH=x86_64 cross-builds Intel on Apple silicon.
set -euo pipefail
cd "$(dirname "$0")/.."

./build.sh

VERSION=$(/usr/libexec/PlistBuddy -c "Print CFBundleShortVersionString" Resources/Info.plist)
ARCH=${MACOS_ARCH:-$(uname -m)}
APP=build.noindex/DigUp.app
DISPLAY_NAME=捞起
OUT=build.noindex/dev-dmg
STAGE="$OUT/stage"
DMG="$OUT/$DISPLAY_NAME-$VERSION-macos-$ARCH-dev.dmg"

rm -rf "$STAGE" "$DMG"
mkdir -p "$STAGE"
ditto "$APP" "$STAGE/$DISPLAY_NAME.app"
ln -s /Applications "$STAGE/Applications"
hdiutil create -quiet -volname "$DISPLAY_NAME" -srcfolder "$STAGE" -fs HFS+ -format UDZO -ov "$DMG"
rm -rf "$STAGE"

echo "Built $DMG ($(du -h "$DMG" | cut -f1))"
