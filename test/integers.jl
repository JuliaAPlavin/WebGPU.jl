@testmodule IntegerInputs begin
    using Random
    rng = Xoshiro(1)
    special = Int64[0, 1, -1, 2, -2, 3, 7, -7, 100, -100, 127, -128, 128, 255, 256, 32767, -32768, 65535,
                    typemax(Int32), typemin(Int32), typemax(UInt32) % Int64, typemax(Int64), typemin(Int64),
                    1 << 40, -(1 << 40) + 3, 12345678901234, 1 << 31, 1 << 32, (1 << 32) - 1]
    vals = vcat(special, rand(rng, Int64, 20), rand(rng, -1000:1000, 20))
    # all pairs
    as = repeat(vals, inner = length(vals))
    bs = repeat(vals, outer = length(vals))
    # integer operations as Int64 -> Int64 functions, the operands cut to `T` (a static parameter,
    # so the closures are isbits)
    cut(op, ::Type{T}) where {T} = (a, b) -> op(a % T, b % T) % Int64
    export as, bs, cut
end

@testitem "integer arithmetic, bits and comparisons of every width" setup = [Harness, IntegerInputs] begin
    ops = [+, -, *, &, |, xor, <, <=, ==, !=, >, min, max, (a, b) -> -a, (a, b) -> ~a, (a, b) -> abs(a),
           (a, b) -> a << (b & 63), (a, b) -> a >> (b & 63), (a, b) -> a >>> (b & 63), (a, b) -> a << (b % UInt8),
           (a, b) -> leading_zeros(a), (a, b) -> trailing_zeros(a), (a, b) -> count_ones(a),
           (a, b) -> bitrotate(a, 3), (a, b) -> bitrotate(a, b), (a, b) -> bitrotate(a, -b),
           (a, b) -> signbit(a), (a, b) -> cmp(a, b), (a, b) -> a * 3 + b * 5 - 7,
           (a, b) -> clamp(a, -100, b), (a, b) -> ifelse(a < b, a, b), (a, b) -> flipsign(a, b)]
    for T in (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64), op in ops
        f = cut(op, T)
        # the expectation is Julia's own result on the CPU
        @test gpu(f, Int64, as, bs) == map(f, as, bs)
    end
end

@testitem "integer division and its errors" setup = [Harness, IntegerInputs] begin
    safe(op) = (a, b) -> iszero(b) || b == -1 ? zero(a) : op(a, b)
    for T in (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64), op in (div, rem, fld, cld, mod, ÷)
        f = cut(safe(op), T)
        @test gpu(f, Int64, as, bs) == map(f, as, bs)
    end
    # division by zero and typemin ÷ -1 throw, which sets the flag
    for T in (Int8, Int32, Int64, UInt32), (a, b) in ((7, 0), (typemin(T), -1))
        T <: Unsigned && b == -1 && continue
        r = gpumap(cut(div, T), Int64, Int64[a], Int64[b])
        @test r.flag == 1
    end
    @test gpumap(cut(rem, Int32), Int64, [5], [3]).flag == 0
end

@testitem "overflow wraps around" setup = [Harness] begin
    @test gpu(x -> x + Int32(1), Int32, Int32[typemax(Int32), -1]) == Int32[typemin(Int32), 0]
    @test gpu(x -> x * x, Int64, [typemax(Int64), 3_000_000_000]) == [1, 9_000_000_000_000_000_000 % Int64]
    @test gpu(x -> (x % UInt8 + 0xf0) % Int32, Int32, Int32[0x20, 0x0f]) == Int32[0x10, 0xff]
    @test gpu(x -> -x, Int64, [typemin(Int64)]) == [typemin(Int64)]
    @test gpu(x -> abs(x), Int32, [typemin(Int32)]) == [typemin(Int32)]
    @test gpu(x -> abs(x), Int64, [typemin(Int64)]) == [typemin(Int64)]
end

@testitem "checked integer arithmetic" setup = [Harness] begin
    @test gpu((a, b) -> Base.checked_add(a, b), Int64, [1, 2], [3, typemax(Int64) - 2]) == [4, typemax(Int64)]
    @test gpumap((a, b) -> Base.checked_add(a, b), Int64, [typemax(Int64)], [1]).flag == 1
    @test gpumap((a, b) -> Base.checked_mul(a, b), Int32, Int32[1 << 20], Int32[1 << 12]).flag == 1
    @test gpu((a, b) -> Base.checked_mul(a, b), Int32, Int32[1 << 10, -7], Int32[1 << 12, 9]) == Int32[1 << 22, -63]
    @test gpumap(x -> Int32(x), Int32, [1 << 40]).flag == 1         # InexactError
    @test gpu(x -> Int32(x), Int32, [-5, 1 << 30]) == Int32[-5, 1 << 30]
    @test gpumap(x -> UInt32(x), UInt32, Int32[-1]).flag == 1
end

@testitem "multiplication with overflow of every width" setup = [Harness, IntegerInputs] begin
    mulo(::Type{T}) where {T} = (a, b) -> ((r, o) = Base.mul_with_overflow(a % T, b % T); (r % Int64, o % Int32))
    for T in (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64)
        @test gpu(mulo(T), Tuple{Int64,Int32}, as, bs) == map(mulo(T), as, bs)
    end
end
