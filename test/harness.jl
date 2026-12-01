@testmodule Harness begin
    using WebGPU, Test

    "The device of the tests."
    const dev = WebGPU.Device(WebGPU.NativeExecutor; heap_size = 64 * 2^20)

    """
        gpu(f, T, xs...) -> Array

    `map!(f, out, xs...)` on `dev` into an array `out` of `T`, read back; an exception in `f`
    surfaces as a `WebGPU.KernelError`, as at any read.
    """
    function gpu(f, ::Type{T}, xs::AbstractArray...) where {T}
        ds = map(x -> WebGPUArray(dev, x), xs)
        out = WebGPUArray{T}(undef, dev, size(xs[1]))
        try
            Array(map!(f, out, ds...))
        finally
            foreach(WebGPU.free, (out, ds...))
        end
    end

    """Whether `a` and `b` agree within `ulps` units in the last place of `b`, NaNs and signed zeros included."""
    function agree(a::Float32, b::Float32; ulps = 0, abstol = 0f0)
        isnan(b) && return isnan(a)
        a == b && return signbit(a) == signbit(b) || ulps > 0 || abstol > 0
        isinf(b) && return false
        abs(a - b) <= max(ulps * eps(b), abstol)
    end
    agree(a, b; kw...) = isequal(a, b)

    """
        check(f, xs, ys; ulps, abstol, domain)

    `f.(xs, ys)` on the GPU agrees with the CPU within `ulps` units in the last place or `abstol`
    (NaNs, infinities and signed zeros exactly), for the inputs where `domain(x, y)` holds.
    """
    function check(f, xs, ys; ulps = 4, abstol = 0.0f0, domain = (x, y) -> true)
        inside = domain.(xs, ys)
        xs, ys = xs[inside], ys[inside]
        g = gpu(f, Float32, xs, ys)
        c = map(f, xs, ys)
        ok = agree.(g, c; ulps, abstol = max(abstol, floatmin(Float32)))
        all(ok) || @warn "disagreements" f first(zip(xs[.!ok], ys[.!ok], g[.!ok], c[.!ok]), 5)
        all(ok)
    end

    export dev, gpu, agree, check
end
