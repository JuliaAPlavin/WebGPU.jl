@testmodule Runtime begin
    using WebGPU
    using GPUCompiler, LLVM, GPUToolbox     # the compiler extension
    const dev = WebGPU.Device(WebGPU.NativeExecutor; heap_size = 64 * 2^20)
    export dev
end

@testitem "upload and read back every kind of element, in any number of dimensions" setup = [Runtime, DataTypes] begin
    using StaticArrays
    samples(i) = (Float32(i) / 3, Int32(-i), UInt32(i) << 20, Int64(i) << 40, UInt64(i) * 0x0123456789abcdef,
                 Point(i, -i), Particle(Point(i, 2i), 0.5f0 * i, -i), (UInt64(i) << 33, Int32(i), Float32(-i)),
                 (a = Float32(i), b = Int32(-i)), SVector{3,Float32}(i, i + 1, i + 2), SMatrix{2,2,Int32}(i, 0, 0, -i),
                 complex(Float32(i), -1.0f0))
    for k in eachindex(samples(1)), dims in ((), (0,), (1,), (7,), (3, 4), (2, 3, 4), (2, 1, 3, 2), (0, 3))
        x = typeof(samples(1)[k])[samples(sum(Tuple(I); init = 0))[k] for I in CartesianIndices(dims)]
        a = WebGPUArray(dev, x)
        @test size(a) == dims && eltype(a) == eltype(x)
        @test Array(a) == x
        @test Array(a) isa Array{eltype(x),length(dims)}
        WebGPU.free(a)
    end
    # the bytes on the device: the host's layout, the padding of a Particle (bytes 12:15) unspecified
    a = WebGPUArray(dev, [Particle(Point(1, 2), 3, 4)])
    b = zeros(UInt8, 24)
    @test WebGPU.heap_read!(b, dev.executor, a.offset) == 0
    @test b[[1:12; 17:24]] == [0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0x40,
                               0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
    WebGPU.free(a)
    # element types are checked at construction
    for x in (Float64[1], [true], Int8[1], Int16[1], Union{Int32,Float32}[Int32(1)], [(1.0f0, true)], [Ref(1)])
        @test_throws "cannot be the element type of a device array" WebGPUArray(dev, x)
    end
    @test_throws "cannot be the element type" WebGPUArray{Float64}(undef, dev, (3,))
    @test_throws "negative dimensions" WebGPUArray{Float32}(undef, dev, (2, -1))
end

@testitem "map and map!: arguments, closures and element types" setup = [Runtime, DataTypes] begin
    using StaticArrays
    xs = Float32[-2, -0.5, 0, 1, 3.5]
    ns = Int32[1, -2, 3, -4, 5]
    ps = [Particle(Point(i, -i), i / 2, i * 1_000_000_007) for i in 1:5]
    vs = [SVector{3,Float32}(i, -i, 2i) for i in 1:5]
    gx, gn, gp, gv = (WebGPUArray(dev, a) for a in (xs, ns, ps, vs))

    y = map(x -> 2x + 1, gx)
    @test y isa WebGPUArray{Float32,1} && y.device === dev
    @test Array(y) == Float32[-3, 0, 1, 3, 8]
    @test Array(map((x, n) -> x * n, gx, gn)) == Float32[-2, 1, 0, -4, 17.5]
    @test Array(map((x, n, p) -> p.position.x + x - n, gx, gn, gp)) == Float32[-2, 3.5, 0, 9, 3.5]
    # structs, tuples and static vectors in and out
    q = map(p -> Particle(Point(p.position.y, p.position.x), 2p.mass, p.id + 1), gp)
    @test eltype(q) == Particle
    @test Array(q) == [Particle(Point(-i, i), i, i * 1_000_000_007 + 1) for i in 1:5]
    t = map((p, n) -> (p.id % Int32 + n, p.mass), gp, gn)
    @test eltype(t) == Tuple{Int32,Float32}
    @test Array(t) == [((i * 1_000_000_007) % Int32 + ns[i], i / 2) for i in 1:5]
    w = map((v, x) -> v * x + SVector(1.0f0, 0.0f0, 0.0f0), gv, gx)
    @test eltype(w) == SVector{3,Float32}
    @test Array(w) == [SVector{3,Float32}(i * xs[i] + 1, -i * xs[i], 2i * xs[i]) for i in 1:5]
    # closures capturing scalars, structs and tuples
    let k = 2.5f0, p = Point(3, 4), s = Settings(true, Int8(-3), 0.5f0, Int16(300), 0x07, -(1 << 40)), tup = (Point(1, 2), Int8(9), true)
        @test Array(map(x -> x * k + p.y, gx)) == xs .* 2.5f0 .+ 4
        @test Array(map(x -> s.enabled ? x * s.scale + s.level + s.count + s.offset + Float32(s.big >> 30) : -x, gx)) ==
              xs .* 0.5f0 .+ (-3 + 300 + 7 - 1024)
        @test Array(map(n -> n + tup[1].y + tup[2] + tup[3], gn)) == ns .+ 12
    end
    # map! into an existing array, of another element type than f returns
    out = WebGPUArray{Int64}(undef, dev, (5,))
    @test map!((x, n) -> n * 3, out, gx, gn) === out
    @test Array(out) == Int64[3, -6, 9, -12, 15]
    # arrays of any dimensions, of the same size
    m = WebGPUArray(dev, Float32[1 2 3; 4 5 6])
    @test Array(map((a, b) -> a * b, m, m)) == Float32[1 4 9; 16 25 36]
    @test_throws DimensionMismatch map(+, gx, WebGPUArray(dev, Float32[1, 2]))
    @test_throws DimensionMismatch map(+, m, WebGPUArray(dev, Float32[1 2; 3 4; 5 6]))
    @test_throws DimensionMismatch map!(+, gx, m, m)
    # empty arrays
    e = WebGPUArray(dev, Float32[])
    @test Array(map(x -> x + 1, e)) == Float32[]
    # the result's element type must be one device arrays can have
    @test_throws "Float64, cannot be the element type of a WebGPUArray" map(x -> 1.0, gx)
    @test_throws "Union{Float32, Int32}, cannot be the element type" map(x -> x > 0 ? x : Int32(1), gx)
    foreach(WebGPU.free, (gx, gn, gp, gv, y, q, t, w, out, m, e))
end

@testitem "closures capturing device arrays, also nested in tuples and structs" setup = [Runtime] begin
    using Adapt
    struct Lookup{A}
        table::A
        scale::Float32
    end
    Adapt.@adapt_structure Lookup
    table = WebGPUArray(dev, Float32[10, 20, 30, 40, 50])
    m = WebGPUArray(dev, Float32[1 2 3; 4 5 6])
    written = WebGPUArray(dev, zeros(Int64, 4))
    is = WebGPUArray(dev, Int32[1, 3, 5, 2])
    out = WebGPUArray{Float32}(undef, dev, (4,))
    let table = table, m = m, written = written, nested = (1.0f0, (m, Lookup(table, 0.5f0)))
        @test Array(map!(i -> table[i] + length(table), out, is)) == Float32[15, 35, 55, 25]
        @test Array(map!(i -> nested[2][2].table[6 - i] * nested[2][2].scale + nested[2][1][2, 1] + nested[1], out, is)) ==
              Float32[25 + 5, 15 + 5, 5 + 5, 20 + 5]
        # writing into a captured array
        map!(i -> (written[i] = 7i; 0.0f0), out, WebGPUArray(dev, Int32[1, 2, 3, 4]))
        @test Array(written) == [7, 14, 21, 28]
        # `map`: the element type of the result is inferred on the device, where the elements can be read
        @test Array(map(i -> Float32(size(m, 2) + i), is)) == Float32[4, 6, 8, 5]
        r = map(i -> table[i], is)
        @test r isa WebGPUArray{Float32,1} && Array(r) == Float32[10, 30, 50, 20]
        r = map(i -> nested[2][2].table[6 - i] * nested[2][2].scale + nested[2][1][2, 1], is)
        @test r isa WebGPUArray{Float32,1} && Array(r) == Float32[29, 19, 9, 24]
        r = map((i, w) -> (w + i, table[i], Lookup(nothing, m[1, i % 3 + 1])), is, written)
        @test eltype(r) == Tuple{Int64,Float32,Lookup{Nothing}}
        @test Array(r) == [(8, 10.0f0, Lookup(nothing, 2.0f0)), (17, 30.0f0, Lookup(nothing, 1.0f0)),
                           (26, 50.0f0, Lookup(nothing, 3.0f0)), (30, 20.0f0, Lookup(nothing, 3.0f0))]
        # reading a device array as a whole
        r = map(i -> foldl(+, table) + foldl(max, m) * i, is)
        @test r isa WebGPUArray{Float32,1} && Array(r) == Float32[156, 168, 180, 162]
        @test_throws "the inferred element type of the result, Float64, cannot be the element type of a WebGPUArray" map(i -> Float64(table[i]), is)
        @test_throws "the inferred element type of the result, Union{Float32, Int32}, cannot be" map(i -> i > 2 ? table[i] : i, is)
    end
    foreach(WebGPU.free, (table, m, written, is, out))
end

@testitem "Adapt moves the arrays inside structs, tuples and closures to the device" setup = [Runtime] begin
    using Adapt, StaticArrays, RectiGrids
    struct Scene{A,B,C}
        density::A
        parts::B
        meta::C
    end
    Adapt.@adapt_structure Scene
    scene = Scene(Float32[1, 2, 3], (Int32[4 5; 6 7], (w = UInt64[8], r = 1:3, k = 2.0f0)), 0x07)
    g = Adapt.adapt(dev, scene)
    @test g.density isa WebGPUArray{Float32,1} && g.parts[1] isa WebGPUArray{Int32,2} && g.parts[2].w isa WebGPUArray{UInt64,1}
    @test g.parts[2].r === 1:3 && g.parts[2].k === 2.0f0 && g.meta === 0x07
    @test Array(g.density) == [1, 2, 3] && Array(g.parts[1]) == [4 5; 6 7] && Array(g.parts[2].w) == [8]
    @test Adapt.adapt(Array, g).parts[1] == [4 5; 6 7]
    # every array that is not isbits, as on the other GPU back-ends: Adapt's wrappers keep their
    # structure, other arrays are copied; isbits (lazy) ones stay
    struct Squares <: AbstractVector{Int32}
        n::Ref{Int}
    end
    Base.size(s::Squares) = (s.n[],)
    Base.getindex(::Squares, i::Int) = Int32(i^2)
    m = Float32[1 2 3; 4 5 6]
    @test Array(Adapt.adapt(dev, Squares(Ref(4)))::WebGPUArray{Int32,1}) == [1, 4, 9, 16]
    @test Array(Adapt.adapt(dev, reshape(m, 3, 2))::WebGPUArray{Float32,2}) == reshape(m, 3, 2)
    for x in (view(m, 2, :), transpose(m), PermutedDimsArray(m, (2, 1)))
        a = Adapt.adapt(dev, x)
        @test typeof(a).name === typeof(x).name && parent(a) isa WebGPUArray{Float32,2} && Array(parent(a)) == m
    end
    for x in (1:3, range(0.0f0, 1.0f0, length = 5), grid(x = 1:3, y = range(0.0f0, 1.0f0, length = 2)), SVector(1, 2))
        @test Adapt.adapt(dev, x) === x
    end
    @test Adapt.adapt(dev, g.density) === g.density
    # the adapted scene in a kernel
    let g = g
        out = WebGPUArray{Float32}(undef, dev, (2,))
        @test Array(map!(j -> g.density[j] * g.parts[1][2, j] + g.parts[2].w[1] + g.parts[2].k, out, WebGPUArray(dev, Int32[1, 2]))) ==
              Float32[1 * 6 + 8 + 2, 2 * 7 + 8 + 2]
    end
end

@testitem "the heap allocator: first fit, reuse, merging, exhaustion, double free" setup = [Runtime] begin
    d = WebGPU.Device(WebGPU.NativeExecutor; heap_size = 4096)
    @test d.free == [4:4095]               # word 0 is the error flag
    a = WebGPUArray{Float32}(undef, d, (250,))
    b = WebGPUArray{Float32}(undef, d, (100,))
    @test (a.offset, b.offset) == (4, 1004)
    WebGPU.free(a)
    @test d.free == [4:1003, 1404:4095]
    c = WebGPUArray{Float32}(undef, d, (50,))            # first fit: in the hole
    big = WebGPUArray{Float32}(undef, d, (300,))         # larger than the hole
    @test (c.offset, big.offset) == (4, 1404)
    @test d.free == [204:1003, 2604:4095]
    # 2292 bytes free in all, but no block of 1600
    err = try WebGPUArray{Float32}(undef, d, (400,)) catch e; e end
    @test err isa WebGPU.OutOfMemory && (err.bytes, err.largest_free) == (1600, 1492)
    @test sprint(showerror, err) == "OutOfMemory: cannot allocate 1600 bytes on the device, its largest free block has 1492 bytes"
    @test_throws WebGPU.OutOfMemory WebGPUArray(d, zeros(Float32, 1024))
    # freeing merges with the free neighbours on either side
    WebGPU.free(b)
    @test d.free == [204:1403, 2604:4095]
    WebGPU.free(big)
    @test d.free == [204:4095]
    WebGPU.free(c)
    @test d.free == [4:4095]
    # the whole heap, and empty arrays (which take a word, to have an offset of their own)
    whole = WebGPUArray(d, collect(UInt32(1):UInt32(1023)))
    @test isempty(d.free) && Array(whole) == 1:1023
    @test_throws WebGPU.OutOfMemory WebGPUArray{Float32}(undef, d, (0,))
    WebGPU.free(whole)
    e1, e2 = WebGPUArray{Float32}(undef, d, (0,)), WebGPUArray{Float32}(undef, d, (0, 5))
    @test (e1.offset, e2.offset) == (4, 8)
    # freed arrays cannot be used
    WebGPU.free(e1)
    @test_throws "has been freed" WebGPU.free(e1)
    @test_throws "has been freed" Array(e1)
    @test_throws "has been freed" map(identity, e1)
    @test sprint(show, e1) == "0-element WebGPUArray{Float32, 1} (freed)"
    close(d)
end

@testitem "arrays over more workgroups than a grid row has (2-D dispatch)" setup = [Runtime] begin
    @test WebGPU.grid(0) == (0, 0, 1)
    @test WebGPU.grid(65535 * 64) == (65535, 1, 1)
    @test WebGPU.grid(65535 * 64 + 1) == (65535, 2, 1)
    for n in (65535 * 64, 65535 * 64 + 1, 65535 * 64 + 1000)
        x = WebGPUArray(dev, collect(UInt32(1):UInt32(n)))
        y = map(v -> v ⊻ 0x5a5a5a5a, x)
        @test Array(y) == collect(UInt32(1):UInt32(n)) .⊻ 0x5a5a5a5a
        WebGPU.free(x); WebGPU.free(y)
    end
end

@testitem "exceptions in kernels surface at the next read, after which the device is usable" setup = [Runtime] begin
    xs = WebGPUArray(dev, Float32[1, 2, 7, 3])
    ys = map(x -> x > 5 ? throw(ArgumentError("too big")) : 2x, xs)
    @test_throws WebGPU.KernelError Array(ys)
    @test sprint(showerror, WebGPU.KernelError()) ==
          "KernelError: an exception was thrown on the device in a kernel run since the previous read"
    # the flag is cleared; the other invocations wrote their results
    @test Array(ys)[[1, 2, 4]] == Float32[2, 4, 6]
    # the flag is the device's: a read of any array reports it
    map!(x -> x > 5 ? error("too big") : x, ys, xs)
    @test_throws WebGPU.KernelError Array(xs)
    @test Array(map(x -> x + 1, xs)) == Float32[2, 3, 8, 4]
    WebGPU.free(xs); WebGPU.free(ys)
end

@testitem "arrays of different devices do not mix" setup = [Runtime] begin
    other = WebGPU.Device(WebGPU.NativeExecutor; heap_size = 4096)
    a, b = WebGPUArray(dev, Float32[1, 2]), WebGPUArray(other, Float32[3, 4])
    @test_throws "a WebGPUArray of another device" map(+, a, b)
    @test_throws "a WebGPUArray of another device" map!(identity, b, a)
    let b = b
        @test_throws "a WebGPUArray of another device" map!(x -> x + b[1], a, a)
    end
    @test Array(map(+, b, b)) == [6, 8]
    close(other)
    @test_throws "the executor is closed" Array(b)
    WebGPU.free(a)
end

@testitem "elements cannot be indexed one by one; show reads none" setup = [Runtime] begin
    a = WebGPUArray(dev, Float32[1 2 3; 4 5 6])
    @test_throws "use Array(x)" a[1]
    @test_throws "use Array(x)" a[2, 3]
    @test_throws "use Array(x)" (a[1] = 5)
    @test_throws "use Array(x)" collect(a)
    @test sprint(show, a) == "2×3 WebGPUArray{Float32, 2}"
    @test sprint(show, MIME("text/plain"), a) == "2×3 WebGPUArray{Float32, 2}"
    @test sprint(show, WebGPUArray(dev, Int32[7])) == "1-element WebGPUArray{Int32, 1}"
    s = similar(a, Int32, (4,))
    @test s isa WebGPUArray{Int32,1} && size(s) == (4,) && s.device === dev
    @test similar(a) isa WebGPUArray{Float32,2} && size(similar(a)) == (2, 3)
end

@testitem "pipelines are cached by shader; argument blocks are limited" setup = [Runtime] begin
    d = WebGPU.Device(WebGPU.NativeExecutor; heap_size = 2^16)
    x = WebGPUArray(d, Float32[1, 2, 3])
    scale(k) = v -> v * k
    @test Array(map(scale(2.0f0), x)) == [2, 4, 6]
    @test Array(map(scale(3.0f0), x)) == [3, 6, 9]        # the same kernel
    @test length(d.pipelines) == 1
    @test Array(map(v -> v - 1, x)) == [0, 1, 2]
    @test length(d.pipelines) == 2
    let big = ntuple(UInt64, 2050)                          # 16400 bytes of arguments
        @test_throws "argument block length" map(v -> v + big[1], x)
    end
    close(d)
    @test isempty(d.pipelines)
    @test_throws "the executor is closed" map(v -> v - 1, x)
end

@testitem "keyed arrays (AxisKeys, NamedDims, RectiGrids) on the device" setup = [Runtime] begin
    using AxisKeys, NamedDims, RectiGrids, Adapt, StaticArrays
    # a pixel grid as Synchray's GPU tests make it: materialised, keyed, adapted
    g = grid(SVector, x = range(-1.0f0, 1.0f0, length = 5), y = range(0.0f0, 2.0f0, length = 3))
    keyed = KeyedArray(collect(AxisKeys.keyless_unname(g)); NamedTuple{dimnames(g)}(axiskeys(g))...)
    gk = Adapt.adapt(dev, keyed)
    @test parent(parent(gk)) isa WebGPUArray{SVector{2,Float32},2}
    f = let c = 0.5f0; v -> v.x * c + v.y; end
    r = map(f, gk)
    @test r isa KeyedArray && parent(parent(r)) isa WebGPUArray{Float32,2}
    @test axiskeys(r) == axiskeys(g) && dimnames(r) == (:x, :y)
    back = Adapt.adapt(Array, r)
    @test back isa KeyedArray && axiskeys(back) == axiskeys(g)
    @test parent(parent(back)) == [x * 0.5f0 + y for x in range(-1.0f0, 1.0f0, length = 5), y in range(0.0f0, 2.0f0, length = 3)]
    # two keyed arrays, and a named one
    w = KeyedArray(WebGPUArray(dev, Float32[1, 2, 3]); t = [10, 20, 30])
    s = map((a, b) -> a * b, w, w)
    @test s isa KeyedArray && axiskeys(s) == ([10, 20, 30],) && Array(parent(parent(s))) == [1, 4, 9]
    n = map(x -> x + 1, NamedDimsArray{(:t,)}(WebGPUArray(dev, Float32[1, 2])))
    @test dimnames(n) == (:t,) && Array(parent(n)) == [2, 3]
end

@testitem "launches and reads dispatch statically" setup = [Runtime, DataTypes] begin
    using JET
    x = rand(Float32, 10)
    a = WebGPUArray(dev, x)
    table = WebGPUArray(dev, Float32[1, 2])
    f = let k = 2.0f0, p = Point(1, 2); v -> v * k + p.y; end
    g = let table = table; v -> v + table[1]; end
    b = map(f, a)
    @test_opt WebGPUArray(dev, x)
    @test_opt map(f, a)
    @test_opt map((u, v) -> u * v, a, b)
    @test_opt map(g, a)
    @test_opt map!(g, b, a)
    @test_opt Array(b)
    @test_opt WebGPU.free(b)
    @test_opt WebGPU.Device(WebGPU.NativeExecutor; heap_size = 4096)
end

@testitem "without the compiler extension, launching says what to load" begin
    project = dirname(Base.active_project())
    code = """using WebGPU; d = WebGPU.Device(WebGPU.NativeExecutor; heap_size = 4096); x = WebGPUArray(d, Float32[1])
              try; map(x -> x + 1, x); catch e; showerror(stdout, e); end
              println("\n---")
              try; map!(x -> x + 1, x, x); catch e; showerror(stdout, e); end"""
    out = split(read(`$(Base.julia_cmd()) --startup-file=no --project=$project -e $code`, String), "\n---\n")
    @test occursin("MethodError: no method matching result_eltype", out[1]) && occursin("load GPUCompiler, LLVM and GPUToolbox", out[1])
    @test occursin("MethodError: no method matching kernel_info", out[2]) && occursin("load GPUCompiler, LLVM and GPUToolbox", out[2])
end
