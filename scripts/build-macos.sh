#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case "${1:-menu}" in
    menu) name=LipLark; source_dir=apps/macos ;;
    ime) name=LipLarkIME; source_dir=apps/macos/InputMethod ;;
    *) echo "Usage: $0 [menu|ime]" >&2; exit 2 ;;
esac
app="$PWD/artifacts/$name.app"
resources="$app/Contents/Resources"
mkdir -p "$app/Contents/MacOS" "$resources/runtime" "$resources/models"
cp "$source_dir/Info.plist" "$app/Contents/"
cp runtime/__init__.py runtime/paths.py runtime/vision.py runtime/utterance.py runtime/service.py "$resources/runtime/"
cp models/__init__.py models/cnvsrc.py "$resources/models/"
printf '%s\n' "${LIPLARK_PYTHON:-$PWD/.venv/bin/python}" > "$resources/python-path"
printf '%s\n' "${LIPLARK_MODELS:-$PWD/.models}" > "$resources/model-path"
export MACOSX_DEPLOYMENT_TARGET=14.0
if [ "$name" = LipLarkIME ]; then
    xcrun swift scripts/ime-icon.swift "$resources/Mark.tiff"
    xcrun swiftc -O "$source_dir"/*.swift apps/macos/LipLark/Session.swift apps/macos/LipLark/Worker.swift -o "$app/Contents/MacOS/$name"
else
    xcrun swiftc -O apps/macos/LipLark/*.swift -o "$app/Contents/MacOS/$name"
fi
codesign --force --sign "${LIPLARK_IDENTITY:--}" "$app"
codesign --verify --strict "$app"
echo "$app"
