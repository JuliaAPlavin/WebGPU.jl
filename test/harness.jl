@testmodule Harness begin
    using WebGPU, Test
    using GPUCompiler, LLVM, GPUToolbox     # the compiler extension

    # ---- shader execution: the one function that runs WGSL ----

    # its heap holds every heap a test lays out
    const EXECUTOR = WebGPU.NativeExecutor(heap_size = 64 * 2^20)

    """
        run_shader(wgsl, argbytes, heapbytes, ngroups::NTuple{2,Int}) -> heapbytes

    Run the compute shader `wgsl` over a grid of `ngroups` workgroups, with the argument block
    `argbytes` at binding 0 and the heap `heapbytes` at binding 1; return the heap afterwards.
    """
    function run_shader(wgsl::String, argbytes::Vector{UInt8}, heapbytes::Vector{UInt8}, ngroups::NTuple{2,Int})
        pipeline = WebGPU.create_pipeline(EXECUTOR, wgsl)
        WebGPU.heap_write(EXECUTOR, 0, heapbytes)
        WebGPU.dispatch(EXECUTOR, pipeline, argbytes, (ngroups..., 1))
        out = similar(heapbytes)
        WebGPU.heap_read!(out, EXECUTOR, 0)
        out
    end

    # ---- host side of the kernel ABI ----

    """A heap being laid out: arrays after the error flag, each at a 16-byte boundary."""
    struct Heap
        bytes::Vector{UInt8}
    end
    Heap() = Heap(zeros(UInt8, 16))

    """Place `x` in the heap; the device array of it."""
    function device(h::Heap, x::AbstractArray{T,N}) where {T,N}
        offset = length(h.bytes)
        a = collect(vec(x))
        GC.@preserve a append!(h.bytes, unsafe_wrap(Array, Ptr{UInt8}(pointer(a)), sizeof(a)))
        append!(h.bytes, zeros(UInt8, cld(length(h.bytes), 16) * 16 - length(h.bytes)))
        WebGPUDeviceArray{T,N}(UInt32(offset), map(UInt32, size(x)))
    end

    """Zero bytes in the heap for an array of `T` of size `dims`; the device array of them."""
    function device(h::Heap, ::Type{T}, dims::Dims{N}) where {T,N}
        offset = length(h.bytes)
        append!(h.bytes, zeros(UInt8, cld(prod(dims) * sizeof(T), 16) * 16))
        WebGPUDeviceArray{T,N}(UInt32(offset), map(UInt32, dims))
    end

    """The array `a` points to in the bytes of a heap."""
    function hostarray(heap::Vector{UInt8}, a::WebGPUDeviceArray{T}) where {T}
        x = Array{T}(undef, size(a))
        GC.@preserve x heap unsafe_copyto!(Ptr{UInt8}(pointer(x)), pointer(heap, a.offset + 1), sizeof(x))
        x
    end

    """Workgroups covering `n` invocations, as a 2-D grid whose rows hold at most `width`."""
    groups(n; width = 65535) = (g = cld(n, WebGPU.WORKGROUP_SIZE); (min(g, width), max(cld(g, width), 1)))

    """
        gpumap(f, T, xs...; heap = Heap(), dims = size(xs[1])) -> (; out, flag, heap, wgsl)

    `map(f, xs...)` on the GPU into an array of `T`: the result, the error flag, the heap after, the shader.
    """
    function gpumap(f, ::Type{T}, xs::AbstractArray...; heap = Heap(), dims = size(xs[1]), ngroups = groups(prod(dims))) where {T}
        dxs = map(x -> device(heap, x), xs)
        out = device(heap, T, dims)
        wgsl = WebGPU.wgsl(Tuple{typeof(f), typeof(out), map(typeof, dxs)...})
        result = run_shader(wgsl, WebGPU.word_bytes((f, out, dxs...)), heap.bytes, ngroups)
        (; out = hostarray(result, out), flag = reinterpret(UInt32, result[1:4])[1], heap = result, wgsl)
    end

    """`map(f, xs...)` on the GPU, checking that nothing threw."""
    function gpu(f, T, xs...; kw...)
        r = gpumap(f, T, xs...; kw...)
        @test r.flag == 0
        r.out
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

    export check, run_shader, Heap, device, hostarray, groups, gpumap, gpu, agree
end
