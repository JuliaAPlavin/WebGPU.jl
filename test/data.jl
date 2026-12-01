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

@testitem "struct and tuple elements" setup = [Harness] begin
    ts = [(Int32(i), Float32(i) / 4, UInt64(i) << 40) for i in 1:20]
    @test gpu(t -> (t[3] >> 40, t[1] + Int32(1), t[2] * 2), Tuple{UInt64,Int32,Float32}, ts) ==
          [(UInt64(i), Int32(i + 1), Float32(i) / 2) for i in 1:20]
    nts = [(a = Float32(i), b = Int32(-i)) for i in 1:10]
    @test gpu(t -> (b = t.b * Int32(2), a = t.a + 1), NamedTuple{(:b, :a),Tuple{Int32,Float32}}, nts) ==
          [(b = Int32(-2i), a = Float32(i + 1)) for i in 1:10]
    @test gpu(x -> x * 3, Int64, [1, -(1 << 40), typemax(Int64) ÷ 3]) == [3, -3 << 40, typemax(Int64) ÷ 3 * 3]
    @test gpu(x -> x ⊻ 0xff00ff00ff00ff00, UInt64, UInt64[1, 2, 3]) == UInt64[1, 2, 3] .⊻ 0xff00ff00ff00ff00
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
