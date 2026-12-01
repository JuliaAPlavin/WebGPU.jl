@testmodule DataTypes begin
    struct Point
        x::Float32
        y::Float32
    end
    struct Particle
        position::Point
        mass::Float32
        id::Int64          # 8-byte aligned: the struct has padding
    end
    struct Settings        # argument-block fields of any size
        enabled::Bool
        level::Int8
        scale::Float32
        count::Int16
        offset::UInt8
        big::Int64
    end
    export Point, Particle, Settings
end

@testitem "struct and tuple elements" setup = [Harness, DataTypes] begin
    ps = [Particle(Point(i, -2i), 0.5f0 * i, i * 1_000_000_007) for i in 1:50]
    out = gpu(p -> Particle(Point(p.position.y, p.position.x), p.mass * 2, p.id + 1), Particle, ps)
    @test out == [Particle(Point(-2i, i), Float32(i), i * 1_000_000_007 + 1) for i in 1:50]
    ts = [(Int32(i), Float32(i) / 4, UInt64(i) << 40) for i in 1:20]
    @test gpu(t -> (t[3] >> 40, t[1] + Int32(1), t[2] * 2), Tuple{UInt64,Int32,Float32}, ts) ==
          [(UInt64(i), Int32(i + 1), Float32(i) / 2) for i in 1:20]
    nts = [(a = Float32(i), b = Int32(-i)) for i in 1:10]
    @test gpu(t -> (b = t.b * Int32(2), a = t.a + 1), NamedTuple{(:b, :a),Tuple{Int32,Float32}}, nts) ==
          [(b = Int32(-2i), a = Float32(i + 1)) for i in 1:10]
    @test gpu(x -> x * 3, Int64, [1, -(1 << 40), typemax(Int64) ÷ 3]) == [3, -3 << 40, typemax(Int64) ÷ 3 * 3]
    @test gpu(x -> x ⊻ 0xff00ff00ff00ff00, UInt64, UInt64[1, 2, 3]) == UInt64[1, 2, 3] .⊻ 0xff00ff00ff00ff00
end

@testitem "multiple arguments" setup = [Harness, DataTypes] begin
    a = Float32.(1:100); b = Int32.(-50:49); c = [Point(i, i) for i in 1:100]
    @test gpu((x, y, p) -> x * y + p.y, Float32, a, b, c) == map((x, y, p) -> x * y + p.y, a, b, c)
    @test gpu((x, y, z, w) -> x + y + z + w, Float32, a, a, a, a) == 4a
end

@testitem "closures capturing scalars, structs and tuples" setup = [Harness, DataTypes] begin
    # in `let`, so that the closures capture the values rather than refer to globals
    let xs = Float32.(1:10), k = 2.5f0, p = Point(3, 4),
        s = Settings(true, Int8(-3), 0.5f0, Int16(300), 0x07, -(1 << 40)),
        stuff = (Point(1, 2), Particle(Point(3, 4), 5, 6), (7.0f0, Int32(8)), Int8(9), true),
        big = ntuple(i -> Float32(i), 64)
        @test gpu(x -> x * k, Float32, xs) == xs .* k
        @test gpu(x -> x * p.x + p.y, Float32, xs) == xs .* 3 .+ 4
        f = x -> s.enabled ? x * s.scale + s.level + s.count + s.offset + Float32(s.big >> 30) : -x
        @test gpu(f, Float32, xs) == Float32.(xs .* 0.5 .- 3 .+ 300 .+ 7 .- 1024)
        g = x -> x + stuff[1].y + stuff[2].position.x + stuff[2].id + stuff[3][2] + stuff[4] + stuff[5]
        @test gpu(g, Float32, xs) == xs .+ (2 + 3 + 6 + 8 + 9 + 1)
        # many fields
        @test gpu(x -> x + big[64] - big[1], Float32, xs) == xs .+ 63
    end
end

@testitem "closures capturing device arrays" setup = [Harness, DataTypes] begin
    heap = Heap()
    table = Float32[10, 20, 30, 40, 50]
    points = [Point(i, -i) for i in 1:5]
    m = Float32[1 2 3; 4 5 6]
    let dtable = device(heap, table), dpoints = device(heap, points), dm = device(heap, m), out = device(heap, zeros(Int64, 4))
        is = Int32[1, 3, 5, 2]
        f = i -> dtable[i] + dpoints[6 - i].y + length(dtable)
        @test gpu(f, Float32, is; heap) == Float32[10 - 5 + 5, 30 - 3 + 5, 50 - 1 + 5, 20 - 4 + 5]
        # 2-D indexing
        @test gpu(j -> dm[2, j] - dm[1, j] + size(dm, 2), Float32, Int32[1, 2, 3]; heap) == [6, 6, 6]
        # out of bounds sets the flag; @inbounds skips the check
        @test gpumap(i -> dtable[i], Float32, Int32[1, 6]; heap).flag == 1
        @test gpumap(i -> dtable[i], Float32, Int32[0]; heap).flag == 1
        @test gpumap(j -> dm[3, j], Float32, Int32[1]; heap).flag == 1
        r = gpumap(i -> @inbounds(dtable[i]), Float32, Int32[1, 6]; heap)
        @test r.flag == 0 && r.out[1] == 10
        # writing into a captured array
        r = gpumap(i -> (out[i] = 7i; i), Int32, Int32[1, 2, 3, 4]; heap)
        @test r.flag == 0 && hostarray(r.heap, out) == [7, 14, 21, 28]
    end
end

@testitem "every element of large arrays, over a 2-D grid of workgroups" setup = [Harness] begin
    n = 200_000
    xs = collect(UInt32(1):UInt32(n))
    # narrow rows, so that the grid has many of them
    @test gpu(x -> x * 0x00000003, UInt32, xs; ngroups = groups(n; width = 7)) == xs .* 0x00000003
    @test gpu(x -> x + 0x00000001, UInt32, xs) == xs .+ 0x00000001
    n = 65535 * 64 + 1000           # more workgroups than a grid row can have
    @test gpu(x -> x ⊻ 0x5a5a5a5a, UInt32, collect(UInt32(1):UInt32(n))) == collect(UInt32(1):UInt32(n)) .⊻ 0x5a5a5a5a
end
