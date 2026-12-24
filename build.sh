#!/bin/bash
# Use the reference runner's pinned dependencies in a separate build directory.
set -euo pipefail
umask 077
configuration=release
worker=worker-release
case "${1:-}" in
    --debug) configuration=debug; worker=worker; shift ;;
    --release) shift ;;
esac
if [[ $# -gt 0 ]]; then
    echo "Usage: $0 [--debug | --release]" >&2
    exit 2
fi
cd "$(dirname "$0")"
here="$PWD"
probe="$here/probe"
runtime="$here/.runtime"
pin=0566fdf778ca83ef14a2f0f7a8d7444da4891163
mkdir -p "$runtime"
cd "$runtime"
if [[ ! -d source ]]; then
    staging="$(mktemp -d "$runtime/stage.XXXXXXXX")"
    git clone --quiet https://github.com/ml-explore/mlx-swift-lm.git "$staging"
    git -C "$staging" checkout --quiet --detach "$pin"
    python3 -B "$probe/fetch_metal.py"
    (cd "$staging" && patch -p1 < "$probe/loader.patch")
    mv "$staging" source
fi
mkdir -p source/RoomProbe
cp "$probe/main.swift" "$probe/MappedNGrams.swift" "$here/Worker.swift" source/RoomProbe/
cp "$probe/Package.resolved" source/
if [[ "$configuration" == release ]]; then
    python3 -B "$here/build_release.py" --prepare-iterator
else
    # The debug worker is built from stock mlx-swift-lm sources.
    python3 -B "$here/build_release.py" --restore-iterator
fi
export CLANG_MODULE_CACHE_PATH="$runtime/clang-cache"
swift build -c "$configuration" --package-path source --scratch-path "$runtime/build" --cache-path "$runtime/cache" \
    --config-path "$runtime/config" --security-path "$runtime/security" --disable-automatic-resolution \
    -Xswiftc -DLOCAL_QWEN_SERVER --product RoomProbe -j 5
if [[ "$configuration" == release ]]; then
    python3 -B "$here/build_release.py"
else
    cp "build/$configuration/RoomProbe" "$worker.new"
fi
mv "$worker.new" "$worker"
if ! cmp -s metal-0.32.5/mlx.metallib mlx.metallib; then
    cp metal-0.32.5/mlx.metallib mlx.metallib.new
    mv mlx.metallib.new mlx.metallib
fi
