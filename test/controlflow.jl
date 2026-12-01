@testitem "branches" setup = [Harness] begin
    xs = Float32[-3, -1, -0.5, 0, 0.25, 0.5, 1, 2, 7, 100, NaN, Inf]
    ys = reverse(xs)
    fs = [(x, y) -> x > 0 ? x : -x,
          (x, y) -> x > y ? (x > 1 ? x * y : x - y) : (y > 2 ? y / 2 : (x < -1 ? x : y)),
          (x, y) -> (x > 0 && y > 0) || (x < -1 && !(y < 0)) ? 1.0f0 : 2.0f0,
          (x, y) -> ifelse(isnan(x), 0.0f0, x) + ifelse(y < 0, y, 0.0f0),
          (x, y) -> begin
              r = 0.0f0
              if x > 1
                  r += 1
                  y > 1 && (r *= 3)
              elseif x > 0
                  r -= 1
              else
                  r = y
              end
              x == y ? r : r + x
          end]
    for f in fs
        @test isequal(gpu(f, Float32, xs, ys), map(f, xs, ys))
    end
    # a many-way branch, which LLVM makes a switch
    g(n) = n == 1 ? 10 : n == 2 ? 25 : n == 3 ? -3 : n == 7 ? 70 : n == 100 ? 1 : n == -5 ? 5 : 0
    ns = collect(Int32, -10:110)
    @test gpu(n -> Int32(g(n)), Int32, ns) == Int32.(g.(ns))
end

@testitem "loops: nested, with breaks, continues and early returns" setup = [Harness] begin
    function nested(x::Float32)
        s = 0.0f0
        for i in 1:10
            i == 3 && continue
            for j in 1:i
                j > 4 && break
                s += x * j
                s > 1000 && return -s
            end
        end
        s
    end
    function whileexits(n::Int64)
        k = 0
        while n != 1
            n = iseven(n) ? n ÷ 2 : 3n + 1
            k += 1
            n == 16 && return 1000 + k
            k > 200 && return -1
        end
        k
    end
    function inconditionals(x::Float32)
        if x > 0
            s = 1.0f0
            while s < x
                s *= 2
            end
            s
        else
            s = 0.0f0
            for k in 1:5
                s -= k * x
                s > 10 && break
            end
            s
        end
    end
    function searching(x::Int32)
        for i in Int32(1):Int32(50)
            for j in i:Int32(50)
                i * j == x && return i * Int32(100) + j
                i * j > x && break
            end
        end
        Int32(-1)
    end
    function counting(x::Float32)   # data-dependent trip counts, a do-while
        n = 0
        while true
            x = x * 0.5f0 + 1
            n += 1
            (abs(x - 2) < 1f-3 || n >= 100) && break
        end
        Float32(n) + x
    end
    xs = Float32[-100, -3, -0.5, 0, 0.5, 1, 3, 17, 200, 1f6]
    for f in (nested, inconditionals, counting)
        @test gpu(f, Float32, xs) == map(f, xs)
    end
    ns = collect(Int64, 1:300)
    @test gpu(whileexits, Int64, ns) == whileexits.(ns)
    ms = Int32[1, 2, 6, 35, 49, 97, 120, 2401, 2500, 2501]
    @test gpu(searching, Int32, ms) == searching.(ms)
end

@testitem "irreducible control flow" setup = [Harness] begin
    # a loop with two entries
    function irreducible(n::Int64)
        i = n
        n > 5 && @goto b
        @label a
        i += 3
        @label b
        i -= 1
        i > 0 && i % 7 != 0 && i < 1000 && @goto a
        return i
    end
    ns = collect(Int64, -3:40)
    @test gpu(irreducible, Int64, ns) == irreducible.(ns)
end

@testitem "loops over ranges and tuples" setup = [Harness] begin
    f(x) = sum(k -> x^k / prod(1:k), 0:8)
    g(x) = prod(t -> t + x, (1.0f0, 2.0f0, 3.0f0))
    h(n) = (s = 0; for i in 1:n, j in i:2:n; s += i * j; end; s)
    xs = Float32[-2, -0.5, 0, 1, 3]
    @test all(agree.(gpu(f, Float32, xs), map(f, xs); ulps = 2))
    @test gpu(g, Float32, xs) == map(g, xs)
    ns = collect(Int64, 0:20)
    @test gpu(h, Int64, ns) == h.(ns)
end
