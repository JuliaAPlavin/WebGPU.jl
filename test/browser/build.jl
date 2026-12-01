# The browser test's build: the expected results of app.jl's cases, natively, and its WebAssembly
# module, compiled with the kernels it launches; both, with the page, into build/.
using WebGPU
using GPUCompiler, LLVM, GPUToolbox     # the compiler extension: kernels are compiled while WasmCodegen infers
using WasmCodegen: WasmCodegen, Entry, Config

include("app.jl")
using .BrowserApp: BrowserApp, CASES, ENTRIES, bench, pipeline_bench

const HERE = @__DIR__
const OUT = joinpath(HERE, "build")
const HEAP_SIZE = 64 * 2^20
const PASSES = 2
const BENCH_SIZES = (256, 1024)
# how the page compares each case
compare(f) = f === BrowserApp.math ? "f32" : f === BrowserApp.compile_error ? "message" : "exact"

json(x::AbstractString) = repr(String(x))
json(x::Real) = string(x)
json(xs::AbstractVector) = "[" * join(map(json, xs), ",") * "]"
json(nt::NamedTuple) = "{" * join(("$(json(string(k))):$(json(v))" for (k, v) in pairs(nt)), ",") * "}"

"The page's sequence of calls natively, on a `NativeExecutor`."
function expected()
    dev = WebGPU.Device(WebGPU.NativeExecutor; heap_size = HEAP_SIZE)
    passes = [[(; name = string(nameof(f)), compare = compare(f), hex = bytes2hex(f(dev))) for f in CASES] for _ in 1:PASSES]
    native_pipeline_bench = reinterpret(Int64, pipeline_bench(dev))
    native_bench = [reinterpret(Int64, bench(dev, n)) for n in BENCH_SIZES]
    close(dev)
    (; heap_size = HEAP_SIZE, passes, bench_sizes = collect(BENCH_SIZES), native_bench, native_pipeline_bench)
end

function build()
    mkpath(OUT)
    exp = expected()
    write(joinpath(OUT, "expected.json"), json(exp))
    entries = [Entry(f, T; name) for (f, T, name) in ENTRIES]
    t = @elapsed c = WasmCodegen.compile(entries; config = Config(import_libraries = ["webgpu"]))
    write(joinpath(OUT, "app.wasm"), c.bytes)
    cp(WasmCodegen.JS_HOST, joinpath(OUT, "julia.mjs"); force = true)
    cp(joinpath(pkgdir(WebGPU), "js", "webgpu.mjs"), joinpath(OUT, "webgpu.mjs"); force = true)
    foreach(f -> cp(joinpath(HERE, "page", f), joinpath(OUT, f); force = true), readdir(joinpath(HERE, "page")))
    println("compiled in $(round(t; digits = 1)) s: app.wasm, $(length(c.bytes)) bytes")
    println("native bench (ns: map!, Array, read 4 B, read all, pull, convert, ok): ", exp.native_bench)
    println("native pipeline bench (ns: first, second launch of 3 kernels): ", exp.native_pipeline_bench)
end

if abspath(PROGRAM_FILE) == @__FILE__
    build()
end
