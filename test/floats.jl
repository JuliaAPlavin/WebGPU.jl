@testmodule FloatInputs begin
    using Random
    rng = Xoshiro(2)
    # no subnormals: WGSL lets implementations flush them to zero, and they do
    special = Float32[0, -0.0, 1, -1, 0.5, -0.5, 1.5, 2.5, -2.5, 3, floatmin(Float32), -floatmin(Float32),
                      floatmax(Float32), -floatmax(Float32), Inf32, -Inf32, NaN32, -NaN32,
                      reinterpret(Float32, 0x7f800001), reinterpret(Float32, 0xffc00001), 16777217, 2f9, -2f9,
                      3f10, 9.3f18, -9.3f18, 1f20, 0.1, 1 / 3, 100, 1f-30, 0.49999997, 8388609, -8388609.5]
    values = vcat(special, randn(rng, Float32, 25) .* 10, Float32.(exp.(randn(rng, 25) .* 10)) .* rand(rng, (-1, 1), 25))
    xs = repeat(values, inner = length(values))
    ys = repeat(values, outer = length(values))
    bits(x::Float32) = reinterpret(UInt32, x)
    """Whether the GPU's `a` is the CPU's `b`: the same bits, any NaN for a NaN, any zero where the CPU's result is subnormal."""
    same(a::UInt32, b::UInt32) = a == b || (isnan(reinterpret(Float32, a)) && isnan(reinterpret(Float32, b))) ||
        (issubnormal(reinterpret(Float32, b)) && iszero(reinterpret(Float32, a)))
    export xs, ys, bits, same
end

@testitem "Float32 operations that are exact" setup = [Harness, FloatInputs] begin
    fs = [(x, y) -> x + y, (x, y) -> x - y, (x, y) -> x * y, (x, y) -> -x, (x, y) -> abs(x), copysign, flipsign,
          (x, y) -> floor(x), (x, y) -> ceil(x), (x, y) -> trunc(x), (x, y) -> round(x),
          (x, y) -> round(x, RoundNearestTiesAway), (x, y) -> round(x, RoundNearestTiesUp), (x, y) -> round(x, RoundUp),
          (x, y) -> round(x, RoundDown), (x, y) -> round(x, RoundToZero),
          (x, y) -> nextfloat(x), (x, y) -> prevfloat(x), (x, y) -> isfinite(x) & !iszero(x) ? significand(x) : x,
          (x, y) -> ifelse(x < y, x, y), (x, y) -> Float32(x == y), (x, y) -> Inf32 - x]
    # not tested: WGSL compilers fold `x * 0`, `x - x` and `(x + y) - y`, which differ for
    # infinities, NaNs, -0 and roundings
    for f in fs
        g = (x, y) -> bits(f(x, y))
        @test all(same.(gpu(g, UInt32, xs, ys), map(g, xs, ys)))
    end
    # fma and muladd: WGSL's fma is as accurate as x * y + z, so rounded once or twice
    for (f, once, twice) in (((x, y) -> fma(x, y, 1.0f0), (x, y) -> fma(x, y, 1.0f0), (x, y) -> x * y + 1.0f0),
                             ((x, y) -> muladd(x, y, x), (x, y) -> fma(x, y, x), (x, y) -> x * y + x))
        g = gpu((x, y) -> bits(f(x, y)), UInt32, xs, ys)
        @test all(same.(g, bits.(once.(xs, ys))) .| same.(g, bits.(twice.(xs, ys))))
    end
    # WGSL's exact builtins, on the numbers where WGSL defines them: finite, and not both zero
    # (whose order WGSL leaves open)
    numbers = isfinite.(xs) .& isfinite.(ys) .& .!(iszero.(xs) .& iszero.(ys))
    builtins = [(min, numbers), (max, numbers), ((x, y) -> minmax(x, y)[1], numbers),
                ((x, y) -> clamp(x, -1.0f0, y), numbers .& (ys .>= -1)),
                ((x, y) -> sign(x), isfinite.(xs) .& .!iszero.(xs)),
                ((x, y) -> ldexp(x, 5), isfinite.(xs) .& (abs.(xs) .< 2.0f0^120)),
                ((x, y) -> ldexp(x, -7), isfinite.(xs)),
                ((x, y) -> frexp(x)[1], isfinite.(xs)), ((x, y) -> Float32(frexp(x)[2]), isfinite.(xs)),
                ((x, y) -> modf(x)[1], isfinite.(xs)), ((x, y) -> modf(x)[2], isfinite.(xs))]
    for (f, inside) in builtins
        g = (x, y) -> bits(f(x, y))
        @test all(same.(gpu(g, UInt32, xs[inside], ys[inside]), map(g, xs[inside], ys[inside])))
    end
end

@testitem "Float32 comparisons and classes" setup = [Harness, FloatInputs] begin
    # ordered comparisons are WGSL's, which leaves NaNs and infinities out
    numbers = isfinite.(xs) .& isfinite.(ys)
    ordered = (x, y) -> UInt32((x < y) + 2(x <= y) + 4(x == y) + 8(x > y) + 16(x >= y) + 32iszero(x) + 64isinteger(x) + 128isone(x))
    @test gpu(ordered, UInt32, xs[numbers], ys[numbers]) == map(ordered, xs[numbers], ys[numbers])
    # Base compares Float32 with 32- and 64-bit integers exactly, in Float64
    withint = (x, y) -> UInt32((x == Int32(3)) + 2(x < Int32(100)) + 4(x == UInt32(7)) + 8(x <= Int64(1) << 40) +
                               16(x == 16777217) + 32(Int64(-2) < x) + 64(x == 8388609) + 128(x < typemax(Int64)))
    @test gpu(withint, UInt32, xs[numbers], ys[numbers]) == map(withint, xs[numbers], ys[numbers])
    # unordered comparisons and classes, NaN included
    unordered = (x, y) -> UInt32((x != y) + 2isequal(x, y) + 4isless(x, y) + 8(!(x < y)) + 16(x === y))
    @test gpu(unordered, UInt32, xs, ys) == map(unordered, xs, ys)
    class = (x, y) -> UInt32(isnan(x) + 2isinf(x) + 4isfinite(x) + 8issubnormal(x) + 16signbit(x))
    @test gpu(class, UInt32, xs, ys) == map(class, xs, ys)
end

@testitem "Float32 remainders: WGSL's %" setup = [Harness] begin
    # the quotient truncated, so the remainder has the sign of x; `mod` from it as in Base
    xs = Float32[5.5, -5.5, 5.5, -5.5, 7.25, 0.75, 6]
    ys = Float32[2, 2, -2, -2, 0.5, 2, 3]
    @test gpu(rem, Float32, xs, ys) == Float32[1.5, -1.5, 1.5, -1.5, 0.25, 0.75, 0]
    @test gpu(mod, Float32, xs, ys) == Float32[1.5, 0.5, -0.5, -1.5, 0.25, 0.75, 0]
    # WGSL's accuracy: x - y * trunc(x / y), within an ulp of the larger operand where the
    # quotient is not within a few ulp of an integer
    us = Float32[(-1)^i * (1 + 97i % 1000) / 7 for i in 1:500]
    vs = Float32[(-1)^(i ÷ 2) * (1 + 31i % 300) / 13 for i in 1:500]
    q = us ./ vs
    inside = abs.(q .- round.(q)) .> 8 .* eps.(q)
    for f in (rem, mod)
        g, c = gpu(f, Float32, us[inside], vs[inside]), map(f, us[inside], vs[inside])
        @test all(abs.(g .- c) .<= eps.(max.(abs.(us[inside]), abs.(vs[inside]))))
    end
end

@testitem "Float32 division and square root, within WGSL's accuracy" setup = [Harness, FloatInputs] begin
    # WGSL: x / y within 2.5 ulp for |y| in [2^-126, 2^126], sqrt as the inverse of inverseSqrt (2 ulp)
    inrange = abs.(ys) .<= 2.0f0^126
    for (f, ulps) in (((x, y) -> x / y, 3), ((x, y) -> inv(y), 3), ((x, y) -> sqrt(abs(y)), 3), ((x, y) -> hypot(x, y), 4))
        g, c = gpu(f, Float32, xs, ys), map(f, xs, ys)
        @test all(agree.(g[inrange], c[inrange]; ulps, abstol = floatmin(Float32)))
    end
end

@testitem "conversions between integers and Float32" setup = [Harness, FloatInputs] begin
    # only values the target type can hold: Julia leaves `unsafe_trunc` of others unspecified
    c(x, lo, hi) = isnan(x) ? 0.0f0 : clamp(x, lo, hi)
    convs = [x -> unsafe_trunc(Int32, c(x, -2f9, 2f9)) % UInt32, x -> unsafe_trunc(UInt32, c(abs(x), 0f0, 4f9)),
             x -> unsafe_trunc(Int64, c(x, -9f18, 9f18)) % UInt32, x -> (unsafe_trunc(Int64, c(x, -9f18, 9f18)) >> 32) % UInt32,
             x -> unsafe_trunc(UInt64, c(abs(x), 0f0, 1.8f19)) >> 20 % UInt32, x -> unsafe_trunc(Int8, c(x, -128f0, 127f0)) % UInt32,
             x -> unsafe_trunc(UInt16, c(abs(x), 0f0, 65535f0)) % UInt32, x -> round(Int32, c(x, -2f9, 2f9)) % UInt32,
             x -> floor(Int64, c(x, -9f18, 9f18)) % UInt32, x -> ceil(Int32, c(x, -2f9, 2f9)) % UInt32,
             x -> bits(Float32(unsafe_trunc(Int64, c(x, -9f18, 9f18)) * 3 + 1)), x -> bits(Float32(bits(x))),
             x -> bits(Float32(reinterpret(Int32, bits(x)))), x -> bits(Float32(bits(x) % UInt8)),
             x -> bits(Float32(reinterpret(Int16, bits(x) % UInt16))), x -> UInt32(Bool(isfinite(x) & (x > 0)))]
    for f in convs
        @test gpu(f, UInt32, xs) == map(f, xs)
    end
    # 64-bit integers, rounded to nearest even; the bits of x and y make up the integer
    wide = [(x, y) -> bits(Float32(reinterpret(UInt64, (bits(x) % UInt64) << 32 | bits(y)))),
            (x, y) -> bits(Float32(reinterpret(Int64, (bits(x) % UInt64) << 32 | bits(y)))),
            (x, y) -> bits(Float32(reinterpret(Int64, (bits(x) % UInt64) << 9 | bits(y))))]
    for f in wide
        @test gpu(f, UInt32, xs, ys) == map(f, xs, ys)
    end
    # throwing conversions
    @test_throws WebGPU.KernelError gpu(x -> Int32(x), Int32, Float32[1.5])
    @test_throws WebGPU.KernelError gpu(x -> trunc(Int32, x), Int32, Float32[3f9])
    @test_throws WebGPU.KernelError gpu(x -> trunc(Int32, x), Int32, Float32[NaN])
    @test gpu(x -> trunc(Int32, x), Int32, Float32[-7.9, 2f9]) == Int32[-7, 2000000000]
    @test gpu(x -> Int64(x), Int64, Float32[-2f15, 1f18]) == [-1999999973982208, 999999984306749440]
end
