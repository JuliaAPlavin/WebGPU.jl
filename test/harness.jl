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

    """
    Whether `a` agrees with `b` within `ulps` units in the last place of `b` or `abstol`, and
    always within `floatmin`: WGSL may flush subnormals to zero and ignore the sign of zero.
    """
    agree(a::Float32, b::Float32; ulps = 0, abstol = 0.0f0) = abs(a - b) <= max(ulps * eps(b), abstol, floatmin(Float32))

    """
        check(f, xs, ys; ulps, abstol, domain)

    `f.(xs, ys)` on the GPU [`agree`](@ref)s with the CPU, for the inputs where `domain(x, y)`
    holds. WGSL may assume that there are no infinities and NaNs, so the inputs and the results
    compared are finite.
    """
    function check(f, xs, ys; ulps = 4, abstol = 0.0f0, domain = (x, y) -> true)
        inside = map((x, y) -> isfinite(x) && isfinite(y) && domain(x, y), xs, ys)
        xs, ys = xs[inside], ys[inside]
        c = map(f, xs, ys)
        keep = isfinite.(c)
        xs, ys, c = xs[keep], ys[keep], c[keep]
        g = gpu(f, Float32, xs, ys)
        ok = agree.(g, c; ulps, abstol)
        all(ok) || @warn "disagreements" f first(zip(xs[.!ok], ys[.!ok], g[.!ok], c[.!ok]), 5)
        all(ok)
    end

    export dev, gpu, agree, check
end
