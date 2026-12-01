@testitem "generic numeric code" setup = [Harness] begin
    xs = Float32[-3, -1.5, -0.25, 0, 0.5, 1, 2.5, 10]
    fs = [x -> evalpoly(x, (1.0f0, -2.0f0, 0.5f0, 0.25f0)),
          x -> muladd(x, 3.0f0, -1.0f0),
          x -> sum(ntuple(i -> x * i, 6)),
          x -> prod(map(t -> t + x, (1.0f0, 2.0f0, 3.0f0))),
          x -> maximum(abs, (x, -2x, 0.5f0)),
          x -> ifelse(x > 0, sqrt(abs(x)), -x),
          x -> foldl((a, b) -> a * 0.5f0 + b, (x, 1.0f0, x, 2.0f0)),
          x -> (s = 0.0f0; for k in 1:5; s += x / k; end; s),
          x -> sum(i -> i * x, 1:10),
          x -> begin a, b = minmax(x, 1.0f0); a - b end,
          x -> reduce(+, (x, x^2, x^3); init = 1.0f0),
          x -> count(>(x), (1.0f0, 2.0f0, 3.0f0)) + 0.5f0]
    for f in fs
        @test all(agree.(gpu(f, Float32, xs), map(f, xs); ulps = 2))
    end
    # integers
    ns = Int64[0, 1, 2, 5, 12, 100, 12345]
    @test gpu(n -> gcd(n, 30), Int64, ns) == gcd.(ns, 30)
    @test gpu(n -> n % 7 + Int64(ispow2(max(n, 1))) + leading_zeros(n), Int64, ns) == ns .% 7 .+ ispow2.(max.(ns, 1)) .+ leading_zeros.(ns)
end

@testitem "StaticArrays and LinearAlgebra" setup = [Harness] begin
    using StaticArrays, LinearAlgebra
    vs = [SVector{3,Float32}(i, -i / 2, 1) for i in 1:20]
    ws = [SVector{3,Float32}(1, i, i^2 / 10) for i in 1:20]
    fs = [(v, w) -> dot(v, w), (v, w) -> norm(v), (v, w) -> sum(cross(v, w)), (v, w) -> norm(normalize(v) - w),
          (v, w) -> (M = SMatrix{3,3}(v..., w..., cross(v, w)...); det(M)),
          (v, w) -> (M = SMatrix{3,3}(v..., w..., 1, 0, 0); sum(M * w) + tr(M) + sum(M' * v)),
          (v, w) -> (a = v[1] / 8; R = SMatrix{2,2}(cos(a), sin(a), -sin(a), cos(a)); norm(R * SVector(w[1], w[2]))),
          (v, w) -> sum(inv(SMatrix{2,2}(v[1], v[2], w[1], w[2] + 1))),
          (v, w) -> maximum(v .* w .+ 1),
          (v, w) -> sum(Diagonal(v) * w)]
    for f in fs
        @test all(agree.(gpu(f, Float32, vs, ws), map(f, vs, ws); ulps = 16, abstol = 1.0f-5))
    end
    # SVector elements and results
    @test gpu((v, w) -> v + 2w, SVector{3,Float32}, vs, ws) == vs .+ 2 .* ws
    @test gpu(v -> SMatrix{2,2}(v[1], v[2], v[3], 1) * SVector(1.0f0, 2.0f0), SVector{2,Float32}, vs) ==
          map(v -> SMatrix{2,2}(v[1], v[2], v[3], 1) * SVector(1.0f0, 2.0f0), vs)
end

@testitem "MVector scratch space" setup = [Harness] begin
    using StaticArrays
    function bubble(x::Float32)
        m = MVector{6,Float32}(x, -x, 2x, 0.5f0, x * x, 3)
        for i in 1:6, j in 1:6-i
            if m[j] > m[j+1]
                m[j], m[j+1] = m[j+1], m[j]
            end
        end
        m[1] + 10m[3] + 100m[6]
    end
    xs = Float32[-2, -0.5, 0, 0.7, 1.5, 4]
    @test gpu(bubble, Float32, xs) == bubble.(xs)
    # (an index known only at run time keeps an MVector on the heap: see the rejection tests)
end
