#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
app="$PWD/artifacts/LipLark.app"
resources="$app/Contents/Resources"
mkdir -p "$app/Contents/MacOS" "$resources/runtime" "$resources/models"
cp apps/macos/Info.plist "$app/Contents/"
cp runtime/__init__.py runtime/paths.py runtime/vision.py runtime/utterance.py runtime/service.py "$resources/runtime/"
cp models/__init__.py models/cnvsrc.py "$resources/models/"
printf '%s\n' "${LIPLARK_PYTHON:-$PWD/.venv/bin/python}" > "$resources/python-path"
printf '%s\n' "${LIPLARK_MODELS:-$PWD/.models}" > "$resources/model-path"
export MACOSX_DEPLOYMENT_TARGET=14.0
xcrun swiftc -O apps/macos/LipLark/*.swift -o "$app/Contents/MacOS/LipLark"
codesign --force --sign "${LIPLARK_IDENTITY:--}" "$app"
codesign --verify --strict "$app"
echo "$app"
