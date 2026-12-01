@testmodule MathInputs begin
    using Random
    rng = Xoshiro(3)
    special = Float32[0, -0.0, 1, -1, 0.5, -0.5, 2, 3, -3, 10, 100, -100, 1f-3, 1f-6, 1f-20, 88, 89, -87, -104,
                      1f10, 1f30, floatmax(Float32), Inf32, -Inf32, NaN32, Float32(pi), Float32(pi / 2), 1f5,
                      0.99999, -0.99999, 1.00001, 0.75, 1.25, floatmin(Float32), 2.0f0^-12, 0.2876821, 0.22314355]
    xs = vcat(special, randn(rng, Float32, 200) .* 3, Float32.(exp.(randn(rng, 200) .* 8)) .* rand(rng, (-1, 1), 200))
    ys = shuffle(rng, xs)
    finite = (x, y) -> isfinite(x) && isfinite(y)
    export xs, ys, finite
end

# The accuracy of WGSL's builtins as WGSL states it, on the arguments where WGSL defines them:
# sin and cos within 2^-11 absolutely on [-π, π]; tan as sin / cos; exp and exp2 within 3 + 2|x|
# ulp; log and log2 within 2^-21 absolutely on [0.5, 2], 3 ulp elsewhere; pow as
# exp2(y * log2(x)), for x > 0; atan2 within 4096 ulp, and asin, acos and atan as it; the
# hyperbolic functions as their formulas in exp, log and sqrt. Base's algorithms, run in
# Float32, are within a few ulp.

@testitem "builtin transcendentals" setup = [Harness, MathInputs] begin
    small = (x, y) -> abs(x) <= Float32(pi)
    @test check((x, y) -> sin(x), xs, ys; abstol = 2.0f0^-11, domain = small)
    @test check((x, y) -> cos(x), xs, ys; abstol = 2.0f0^-11, domain = small)
    @test check((x, y) -> tan(x), xs, ys; ulps = 64, abstol = 2.0f0^-10, domain = (x, y) -> abs(x) <= 1.5f0)
    @test check((x, y) -> sum(sincos(x)), xs, ys; abstol = 2.0f0^-10, domain = small)
    @test check((x, y) -> exp(x), xs, ys; ulps = 200, domain = (x, y) -> abs(x) < 88)
    @test check((x, y) -> exp2(x), xs, ys; ulps = 260, domain = (x, y) -> abs(x) < 126)
    positive = (x, y) -> x != 0 && isfinite(x)
    @test check((x, y) -> log(abs(x)), xs, ys; ulps = 8, abstol = 2.0f0^-21, domain = positive)
    @test check((x, y) -> log2(abs(x)), xs, ys; ulps = 8, abstol = 2.0f0^-21, domain = positive)
    @test check((x, y) -> log10(abs(x)), xs, ys; ulps = 8, abstol = 2.0f0^-21, domain = positive)
    @test check((x, y) -> atan(x, y), xs, ys; ulps = 4096, domain = (x, y) -> finite(x, y) && !(iszero(x) && iszero(y)))
    @test check((x, y) -> asin(x), xs, ys; ulps = 4096, domain = (x, y) -> abs(x) <= 1)
    @test check((x, y) -> acos(x), xs, ys; ulps = 4096, domain = (x, y) -> abs(x) <= 1)
    @test check((x, y) -> atan(x), xs, ys; ulps = 4096, domain = finite)
    # the formulas lose digits to cancellation near 0 (sinh, tanh, asinh, atanh) and 1 (acosh:
    # x * x - 1 is within 2^-24 of the exact, so sqrt(x * x - 1) within about 2^-13 near 1)
    @test check((x, y) -> sinh(x), xs, ys; ulps = 200, abstol = 2.0f0^-20, domain = (x, y) -> abs(x) < 88)
    @test check((x, y) -> cosh(x), xs, ys; ulps = 200, domain = (x, y) -> abs(x) < 88)
    @test check((x, y) -> tanh(x), xs, ys; ulps = 200, abstol = 2.0f0^-20, domain = (x, y) -> abs(x) < 40)
    @test check((x, y) -> asinh(x), xs, ys; ulps = 8, abstol = 2.0f0^-20, domain = (x, y) -> abs(x) < 1f18)
    @test check((x, y) -> acosh(abs(x) + 1.0f0), xs, ys; ulps = 8, abstol = 2.0f0^-13, domain = (x, y) -> abs(x) < 1f18)
    @test check((x, y) -> atanh(x), xs, ys; ulps = 8, abstol = 2.0f0^-20, domain = (x, y) -> abs(x) < 1)
    # radians and degrees: one multiplication, with the constant rounded
    @test check((x, y) -> deg2rad(x), xs, ys; ulps = 1, domain = finite)
    @test check((x, y) -> rad2deg(x), xs, ys; ulps = 1, domain = (x, y) -> abs(x) < 1f36)
    # no DomainErrors
    for f in (x -> asin(x), x -> sqrt(x), x -> log(x), x -> acosh(x), x -> x^0.5f0)
        @test gpu(f, Float32, Float32[-2]) isa Vector{Float32}
    end
end

@testitem "functions without a WGSL builtin" setup = [Harness, MathInputs] begin
    # as formulas in builtins, with their accuracy: exp(x) - 1, log(1 + x), the cube root as a
    # power (|exponent| <= 43), sin(πx), cos(πx), tan(πx)
    @test check((x, y) -> expm1(x), xs, ys; ulps = 200, abstol = 2.0f0^-19, domain = (x, y) -> abs(x) < 88)
    @test check((x, y) -> log1p(abs(x)), xs, ys; ulps = 8, abstol = 2.0f0^-20, domain = finite)
    @test check((x, y) -> cbrt(x), xs, ys; ulps = 180, domain = (x, y) -> x != 0 && isfinite(x))
    unit = (x, y) -> abs(x) <= 1
    @test check((x, y) -> sinpi(x), xs, ys; abstol = 2.0f0^-11, domain = unit)
    @test check((x, y) -> cospi(x), xs, ys; abstol = 2.0f0^-11, domain = unit)
    @test check((x, y) -> tanpi(x), xs, ys; ulps = 64, abstol = 2.0f0^-10, domain = (x, y) -> abs(x) <= 0.45f0)
    @test check((x, y) -> sum(sincospi(x)), xs, ys; abstol = 2.0f0^-10, domain = unit)
    # Base's sinc: a polynomial below 0.05, sinpi(x) / (πx) above
    @test check((x, y) -> sinc(x), xs, ys; ulps = 8, domain = (x, y) -> abs(x) < 0.05f0)
    @test check((x, y) -> sinc(x), xs, ys; abstol = 2.0f0^-8, domain = (x, y) -> 0.05f0 <= abs(x) <= 1)
    # Base's degree functions reduce to [-45°, 45°] by `rem`, WGSL's %, then take the builtins
    degrees = (x, y) -> abs(x) < 1f5
    @test check((x, y) -> sind(x), xs, ys; ulps = 4, abstol = 2.0f0^-11, domain = degrees)
    @test check((x, y) -> cosd(x), xs, ys; ulps = 4, abstol = 2.0f0^-11, domain = degrees)
    # Base's own, in Float32
    @test check((x, y) -> exp10(x), xs, ys; ulps = 2, domain = (x, y) -> abs(x) < 37)
    @test check((x, y) -> hypot(x, y), xs, ys; ulps = 2)
    @test check((x, y) -> rem2pi(x, RoundNearest), xs, ys; ulps = 2, domain = finite)
    @test check((x, y) -> mod2pi(x), xs, ys; ulps = 2, domain = finite)
    # exceptions of Base's code
    @test_throws WebGPU.KernelError gpu(x -> sind(x), Float32, Float32[-Inf])
end

@testitem "powers" setup = [Harness, MathInputs] begin
    # WGSL's pow: exp2's error, 3 + 2|z| ulp for z = y * log2(x), and log2's, scaled by y; for
    # |z| < 30 and |y| <= 16 within 128 ulp
    moderate(x, y) = x > 0 && isfinite(x) && abs(y) <= 16 && abs(y * log2(x)) < 30
    @test check((x, y) -> x^y, xs, ys; ulps = 128, domain = moderate)
    @test check((x, y) -> x^round(y), xs, ys; ulps = 128, domain = (x, y) -> moderate(x, round(y)))
    @test check((x, y) -> @fastmath(x^y), xs, ys; ulps = 128, domain = moderate)
    @test check((x, y) -> x^0.5f0, xs, ys; ulps = 128, domain = (x, y) -> moderate(x, 0.5f0))
    # integer powers: by multiplication from -2 to 3, else pow of |x| with the sign of odd powers
    n(y) = unsafe_trunc(Int32, clamp(y, -16, 16))
    @test check((x, y) -> x^n(y), xs, ys; ulps = 128, domain = (x, y) -> isfinite(y) && moderate(abs(x), n(y)))
    @test check((x, y) -> x^5, xs, ys; ulps = 128, domain = (x, y) -> moderate(abs(x), 5))
    @test check((x, y) -> x^3, xs, ys; ulps = 0)
    @test check((x, y) -> x^2, xs, ys; ulps = 0)
    @test check((x, y) -> x^-2, xs, ys; ulps = 3)
    @test check((x, y) -> @fastmath(x^3), xs, ys; ulps = 0)
    @test gpu((x, n) -> x^unsafe_trunc(Int32, n), Float32, Float32[0, -0.0, -2, -2, -2, 3], Float32[2, 3, 3, -1, -2, 0]) ==
          Float32[0, -0.0, -8, -0.5, 0.25, 1]
    @test_throws WebGPU.KernelError gpu(x -> 2^x, Int64, [-1])                  # DomainError
end

@testitem "min and max" setup = [Harness, MathInputs] begin
    # WGSL's min and max: NaNs and the order of zeros are theirs
    numbers = (x, y) -> finite(x, y) && !(iszero(x) && iszero(y))
    @test check(min, xs, ys; ulps = 0, domain = numbers)
    @test check(max, xs, ys; ulps = 0, domain = numbers)
    @test check((x, y) -> minimum((x, y, 1.0f0)), xs, ys; ulps = 0, domain = numbers)
    @test check((x, y) -> maximum((x, y, -1.0f0)), xs, ys; ulps = 0, domain = numbers)
    @test check((x, y) -> @fastmath(min(x, y) + max(x, y)), xs, ys; ulps = 0, domain = numbers)
end

@testitem "fast math" setup = [Harness, MathInputs] begin
    finite = (x, y) -> isfinite(x) && isfinite(y) && abs(x) < 1f10 && abs(y) < 1f10
    @test check((x, y) -> @fastmath(x * x + abs(y) / (abs(x) + 1.0f0)), xs, ys; ulps = 64, domain = finite)
    @test check((x, y) -> @fastmath(sin(x) + cos(y)), xs, ys; abstol = 2.0f0^-10, domain = (x, y) -> abs(x) <= pi && abs(y) <= pi)
    @test check((x, y) -> @fastmath(exp(x)), xs, ys; ulps = 200, domain = (x, y) -> abs(x) < 80)
    @test check((x, y) -> @fastmath(exp2(x)), xs, ys; ulps = 260, domain = (x, y) -> abs(x) < 126)
    @test check((x, y) -> @fastmath(log(abs(x))), xs, ys; ulps = 8, abstol = 2.0f0^-21, domain = (x, y) -> x != 0 && isfinite(x))
    @test check((x, y) -> @fastmath(sqrt(abs(x))), xs, ys; ulps = 3, domain = finite)
    @test check((x, y) -> @fastmath(hypot(x, y)), xs, ys; ulps = 4, domain = (x, y) -> abs(x) < 1f18 && abs(y) < 1f18)
    @test check((x, y) -> @fastmath(inv(x)), xs, ys; ulps = 3, domain = (x, y) -> x != 0 && abs(x) < 1f37)
end

@testitem "complex Float32" setup = [Harness, MathInputs] begin
    moderate = (x, y) -> abs(x) < 1f15 && abs(y) < 1f15
    @test check((x, y) -> abs(complex(x, y)), xs, ys; ulps = 2)
    @test check((x, y) -> real(complex(x, y) * complex(y, x) / complex(1.0f0, x)), xs, ys; ulps = 16, abstol = 1f-6, domain = moderate)
    @test check((x, y) -> imag(inv(complex(x, y))), xs, ys; ulps = 8, domain = moderate)
    @test check((x, y) -> angle(complex(x, y)), xs, ys; ulps = 4096, domain = (x, y) -> finite(x, y) && !(iszero(x) && iszero(y)))
end
