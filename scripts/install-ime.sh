#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
./scripts/build-macos.sh ime
xcrun swiftc scripts/register-ime.swift -o artifacts/register-ime
dir="$HOME/Library/Input Methods"
app="$dir/LipLarkIME.app"
mkdir -p "$dir"
if [ -e "$app" ]; then
    [ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$app/Contents/Info.plist")" = org.liplark.inputmethod.LipLark ] || exit 1
    ditto "$app" artifacts/LipLarkIME-previous.app
fi
ditto artifacts/LipLarkIME.app "$app"
codesign --verify --strict "$app"
artifacts/register-ime "$app" --register --enable
# TIS updates may reach new processes after the original source object goes stale.
for attempt in 1 2 3 4 5; do
    sleep 1
    if artifacts/register-ime "$app" --verify; then exit 0; fi
done
echo "已安装，请在系统设置 → 键盘 → 输入法中添加默鸣唇语。" >&2
exit 1
