#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
app=artifacts/ime-test.app
mkdir -p "$app/Contents/MacOS"
sed -e 's/org.liplark.inputmethod.LipLark/org.liplark.test/g' -e 's/LipLarkIME/ime-test/g' apps/macos/InputMethod/Info.plist > "$app/Contents/Info.plist"
xcrun swiftc apps/macos/InputMethod/Controller.swift apps/macos/InputMethod/Panel.swift \
    apps/macos/LipLark/Session.swift apps/macos/LipLark/Worker.swift tests/ime/main.swift -o "$app/Contents/MacOS/ime-test"
"$app/Contents/MacOS/ime-test"
