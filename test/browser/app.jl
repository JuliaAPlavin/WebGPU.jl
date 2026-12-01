# The browser test's program: cases that run kernels on a device and return the bytes of their
# results. build.jl runs them natively (NativeExecutor), for the expected bytes, and compiles the
# entry points below to WebAssembly (JSExecutor), which the page (page/worker.js) runs and compares.
module BrowserApp

using WebGPU: WebGPU, WebGPUArray, Device, JSExecutor, JSPipeline, KernelError, OutOfMemory, WebGPUError, free
using Adapt: Adapt
using StaticArrays: SVector

struct Point
    x::Float32
    y::Float32
end
struct Particle      # padding after `mass`
    position::Point
    mass::Float32
    id::Int64
end
struct Lookup{A}
    table::A
    scale::Float32
end
Adapt.@adapt_structure Lookup

"The bytes of the elements of `x`, in the host's layout, padding zero."
function bytes(x::AbstractArray{T}) where {T}
    out = zeros(UInt8, sizeof(T) * length(x))
    for (i, v) in enumerate(x)
        WebGPU.store_bytes!(out, (i - 1) * sizeof(T), v)
    end
    out
end
bytes(x::Integer) = bytes([Int64(x)])
together(parts::Vector{UInt8}...) = reduce(vcat, parts)

floats(n) = Float32[(i * 37 % 101 - 50) / 7 for i in 1:n]
ints(n) = Int64[(i * 7919 % 20011 - 10000) * (i % 5 == 0 ? 1_000_003 : 1) for i in 1:n]

"Round trips of every kind of element, in one and two dimensions."
function elements(dev)
    samples = (floats(10), Int32.(ints(10) .% 30000), UInt32[i * 0x10203 for i in 1:7], ints(9),
               UInt64[i * 0x0123456789abcdef for i in 1:5], [Particle(Point(i, -i), i / 2, i * 1_000_000_007) for i in 1:4],
               [(UInt64(i) << 33, Int32(-i), Float32(i)) for i in 1:3], [(a = Float32(i), b = Int32(-i)) for i in 1:3],
               [SVector{3,Float32}(i, i + 1, -i) for i in 1:4], [complex(Float32(i), -1.0f0) for i in 1:3],
               reshape(floats(12), 3, 4), Float32[])
    together(map(samples) do x
        a = WebGPUArray(dev, x)
        b = bytes(Array(a))
        free(a)
        b
    end...)
end

"Arithmetic that WGSL rounds correctly, and integers of 32 and 64 bits, to compare bit for bit."
function exact(dev)
    xs, ys = WebGPUArray(dev, floats(1000)), WebGPUArray(dev, reverse(floats(1000)))
    ns, ms = WebGPUArray(dev, ints(1000)), WebGPUArray(dev, Int32.(ints(1000) .% 1000))
    us = WebGPUArray(dev, UInt64[i * 0x9e3779b97f4a7c15 for i in 1:1000])
    results = (map(x -> 2x + 1, xs), map((x, y) -> x * y - x + y * 0.25f0, xs, ys), map(x -> floor(x) + abs(x), xs),
               map((n, m) -> n * m + (n >> 3) ⊻ m, ns, ms), map((n, m) -> n ÷ (m | 1) + n % 7, ns, ms),
               map(u -> bitrotate(u, 13) + u >>> 5 + count_ones(u), us),
               map((u, m) -> Base.mul_with_overflow(u, u + m % UInt64)[1] ⊻ leading_zeros(u), us, ms),
               map((n, x) -> unsafe_trunc(Int32, x * 1000) + Int32(n % 1000), ns, xs))
    out = together(map(r -> bytes(Array(r)), results)...)
    foreach(free, (xs, ys, ns, ms, us, results...))
    out
end

"Math builtins and division, which WGSL computes to some accuracy: Float32 results, compared with a tolerance."
function math(dev)
    xs = WebGPUArray(dev, floats(1000))
    results = (map(x -> sin(x) * cos(2x) + exp(x / 10), xs), map(x -> sqrt(abs(x)) + log(1 + abs(x)) - atan(x, 2.0f0), xs),
               map(x -> abs(x)^1.5f0 / (1 + x * x) + tanh(x), xs))
    out = together(map(r -> bytes(Array(r)), results)...)
    foreach(free, (xs, results...))
    out
end

"Structs, tuples and static vectors in and out, and closures capturing scalars, structs and device arrays."
function closures(dev)
    ps = WebGPUArray(dev, [Particle(Point(i, -i), i / 2, i * 1_000_000_007) for i in 1:100])
    vs = WebGPUArray(dev, [SVector{3,Float32}(i, -i, 2i) for i in 1:100])
    is = WebGPUArray(dev, Int32[i % 7 + 1 for i in 1:100])
    table = WebGPUArray(dev, Float32[10, 20, 30, 40, 50, 60, 70])
    m = WebGPUArray(dev, Float32[1 2 3; 4 5 6])
    written = WebGPUArray(dev, zeros(Int64, 7))
    out = WebGPUArray{Float32}(undef, dev, (100,))
    k, p, nested = 2.5f0, Point(3, 4), (1.0f0, (m, Lookup(table, 0.5f0)))
    results = (map(q -> Particle(Point(q.position.y * k, q.position.x + p.y), 2q.mass, q.id + 1), ps),
               map((q, i) -> (q.id % Int32 + i, q.mass * k), ps, is),
               map((v, i) -> v * Float32(i) + SVector(p.x, p.y, k), vs, is),
               map(i -> table[i] + length(table), is),
               map((i, q) -> nested[2][2].table[8 - i] * nested[2][2].scale + nested[2][1][2, i % 3 + 1] + q.mass, is, ps),
               map(i -> (Lookup(nothing, table[i] * k), i), is))
    sevens, zs = WebGPUArray(dev, Int32[1, 2, 3, 4, 5, 6, 7]), WebGPUArray{Float32}(undef, dev, (7,))
    map!(i -> (written[i] = 7i; 0.0f0), zs, sevens)
    map!((i, q) -> m[1, i % 3 + 1] * q.mass, out, is, ps)
    b = together(map(r -> bytes(Array(r)), results)..., bytes(Array(written)), bytes(Array(out)))
    foreach(free, (ps, vs, is, table, m, written, out, sevens, zs, results...))
    b
end

"Errors: their codes, and that the device works after each."
function errors(dev)
    xs = WebGPUArray(dev, Float32[1, 2, 7, 3])
    codes = Int64[]
    ys = map(x -> x > 5 ? throw(ArgumentError("too big")) : 2x, xs)
    push!(codes, try Array(ys); 0 catch e; e isa KernelError ? 1 : 2 end)
    after = Array(ys)[[1, 2, 4]]
    push!(codes, try WebGPUArray{Float32}(undef, dev, (2^30,)); 0 catch e; e isa OutOfMemory ? e.bytes : -1 end)
    push!(codes, try map(+, xs, WebGPUArray(dev, Float32[1])); 0 catch e; e isa DimensionMismatch ? 3 : 4 end)
    ex = dev.executor
    push!(codes, try WebGPU.create_pipeline(ex, "fn main( {"); 0 catch e; e isa WebGPUError ? 5 : 6 end)
    # a dispatch that WebGPU rejects: natively at once, in the browser at the next read
    p = WebGPU.create_pipeline(ex, first(WebGPU.kernel_info(Tuple{typeof(identity), WebGPU.WebGPUDeviceArray{Float32,1}, WebGPU.WebGPUDeviceArray{Float32,1}})))
    push!(codes, try WebGPU.dispatch(ex, p, zeros(UInt8, 32), (70000, 1, 1)); WebGPU.heap_read(ex, 0, 4); 0 catch e; e isa WebGPUError ? 7 : 8 end)
    push!(codes, try WebGPU.heap_read(ex, 2, 4); 0 catch e; e isa ArgumentError ? 9 : 10 end)
    push!(codes, length(WebGPU.heap_read(ex, 0, 0)))
    # more than the default limits allow (natively and in the browser: 128 MiB)
    push!(codes, try Device(typeof(ex); heap_size = 2^28); 0 catch e; e isa ArgumentError ? 13 : 14 end)
    free(ys)
    push!(codes, try Array(ys); 0 catch e; e isa ArgumentError ? 11 : 12 end)
    b = together(bytes(codes), bytes(after), bytes(Array(map(x -> x + 1, xs))))
    free(xs)
    b
end

"The message of a WGSL compile error, as the executor reports it (not compared: compilers word them differently)."
compile_error(dev) = try
    WebGPU.create_pipeline(dev.executor, "fn main( {")
    UInt8[]
catch e
    e isa WebGPUError ? Vector{UInt8}(e.msg) : UInt8[]
end

"More workgroups than a grid row has (2-D dispatch): a checksum of the result."
function large(dev)
    n = 65535 * 64 + 1000
    x = WebGPUArray(dev, collect(UInt32(1):UInt32(n)))
    y = map(v -> v ⊻ 0x5a5a5a5a, x)
    r = Array(y)
    s = sum(UInt64, r) ⊻ (UInt64(r[end]) << 32)
    free(x); free(y)
    bytes([s % Int64, length(r)])
end

pipelines(dev) = bytes(length(dev.pipelines))

const CASES = (elements, exact, math, closures, errors, compile_error, large, pipelines)

"""
Timings in ns of a warm `map` of `n`×`n` Float32 and of `Array` of its result, and of the parts of
`Array`, repeated: a read of 4 bytes (a round trip to the GPU), of the result, pulling its bytes
into Julia again (JSExecutor only), and making the array of them.
"""
function bench(dev, n::Int)
    ex = dev.executor
    x = WebGPUArray(dev, floats(n * n))
    f = v -> v * 2 + 1
    y = map(f, x)
    Array(y)
    t = Int64[]
    lap!(t, () -> map!(f, y, x))
    a = lap!(t, () -> Array(y))
    lap!(t, () -> WebGPU.heap_read(ex, 0, 4))
    raw = lap!(t, () -> WebGPU.heap_read(ex, y.offset, 4 * n * n))
    lap!(t, () -> pull(ex, 4 * n * n))
    c = lap!(t, () -> [WebGPU.load_bytes(Float32, raw, 4 * (i - 1)) for i in 1:n*n])
    push!(t, c == a)
    free(x); free(y)
    bytes(t)
end
pull(ex::JSExecutor, len) = WebGPU.pull_bytes(ex.id, len)
pull(ex, len) = nothing

"`f()`, its time in ns pushed to `t`."
lap!(t, f) = (t0 = time_ns(); r = f(); push!(t, Int64(time_ns() - t0)); r)

"Timings in ns of the first and the second launch of each of three kernels: the first creates the pipeline."
function pipeline_bench(dev)
    x = WebGPUArray(dev, floats(1024))
    t = Int64[]
    twice(f) = (y = lap!(t, () -> map(f, x)); lap!(t, () -> map!(f, y, x)); Array(y); free(y))
    twice(v -> v * 3 - 1)
    twice(v -> sin(v) * cos(v) + exp(v))
    twice(v -> v > 0 ? sqrt(v) : v^3)
    free(x)
    bytes(t)
end

## the WebAssembly module's entry points

const DEV = Ref{Device{JSExecutor,JSPipeline}}()
const RESULT = Ref(UInt8[])

start(heap_size::Int64) = (DEV[] = Device(JSExecutor; heap_size); Int64(sum(length, DEV[].free)))
run_case(f) = (RESULT[] = f(DEV[]); Int64(length(RESULT[])))
run_bench(n::Int64) = (RESULT[] = bench(DEV[], n); Int64(length(RESULT[])))
run_pipeline_bench() = (RESULT[] = pipeline_bench(DEV[]); Int64(length(RESULT[])))
"Bytes `8k+1:8k+8` of the last result."
function result_word(k::Int64)
    r = RESULT[]
    foldl((w, j) -> w | (UInt64(8k + j <= length(r) ? r[8k+j] : 0x00) << (8 * (j - 1))), 1:8; init = UInt64(0))
end
"Closing: the device rejects launches afterwards."
function finish()
    dev = DEV[]
    x = WebGPUArray(dev, Float32[1, 2])
    close(dev)
    try map(v -> v + 1, x); Int64(0) catch e; e isa ArgumentError ? Int64(1) : Int64(2) end
end

const ENTRIES = [(start, (Int64,), "start"); [(() -> run_case(f), (), string(nameof(f))) for f in CASES];
                 (run_bench, (Int64,), "bench"); (run_pipeline_bench, (), "pipeline_bench"); (result_word, (Int64,), "result_word"); (finish, (), "finish")]

end
