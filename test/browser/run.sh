#!/bin/sh
# The browser test: builds build/ (build.jl: the expected results natively, and the WebAssembly module)
# and runs it in headless Chromium on the GPU (run.mjs; Chromium at $CHROME, default /usr/bin/chromium-browser).
set -e
cd "$(dirname "$0")"
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. build.jl
node --experimental-websocket run.mjs
