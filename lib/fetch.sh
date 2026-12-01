#!/bin/sh
# Fetch the wgpu-native release that the native executor loads, and whose headers src/host/native.jl's structs
# were transcribed from.
set -eu
cd "$(dirname "$0")"
v=v29.0.1.1
zip=wgpu-linux-x86_64-release.zip
tmp=$(mktemp -d)
curl -sSfL -o "$tmp/$zip" "https://github.com/gfx-rs/wgpu-native/releases/download/$v/$zip"
echo "95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a  $tmp/$zip" | sha256sum -c -
unzip -qo "$tmp/$zip" lib/libwgpu_native.so 'include/*' -d "$tmp/x"
mv "$tmp/x/lib/libwgpu_native.so" .
rm -rf include && mv "$tmp/x/include" .
rm -rf "$tmp"
