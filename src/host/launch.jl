"""The Adapt target turning the `WebGPUArray`s of `device` into the `WebGPUDeviceArray`s kernels take."""
struct KernelAdaptor{D<:Device}
    device::D
end

function Adapt.adapt_storage(to::KernelAdaptor, x::WebGPUArray{T,N}) where {T,N}
    x.device === to.device || throw(ArgumentError("a WebGPUArray of another device"))
    WebGPUDeviceArray{T,N}(UInt32(heap_offset(x)), map(UInt32, x.dims))
end

"""Workgroups covering `n` invocations, as the kernel expects: rows of at most 65535, WebGPU's limit."""
grid(n::Int) = (g = cld(n, WORKGROUP_SIZE); (min(g, 65535), cld(g, 65535), 1))

"""Launch `out[i] = f(xs[1][i], ...)` on the device of `to`."""
function launch(to::KernelAdaptor, f, out::WebGPUArray, xs::Tuple)
    all(x -> axes(x) == axes(out), xs) ||
        throw(DimensionMismatch("map over arrays of sizes $(join(map(x -> Base.dims2string(size(x)), xs), ", ")) " *
                                "into one of size $(Base.dims2string(size(out)))"))
    args = (Adapt.adapt(to, f), Adapt.adapt(to, out), map(x -> Adapt.adapt(to, x), xs)...)
    wgsl, key = kernel_info(typeof(args))
    ex = to.device.executor
    pipeline = get!(() -> create_pipeline(ex, wgsl), to.device.pipelines, key)
    dispatch(ex, pipeline, word_bytes(args), grid(length(out)))
end

"""`map` on the device, into a new array of the element type `f` infers to on the device side."""
function Base.map(f, x::WebGPUArray, xs::WebGPUArray...)
    to = KernelAdaptor(x.device)
    T = result_eltype(typeof(Adapt.adapt(to, f)), Tuple{eltype(x), map(eltype, xs)...})
    isconcretetype(T) && heap_eltype_ok(T) || throw(ArgumentError(
        "map: the inferred element type of the result, $T, cannot be the element type of a WebGPUArray"))
    out = similar(x, T)
    launch(to, f, out, (x, xs...))
    out
end

function Base.map!(f, out::WebGPUArray, x::WebGPUArray, xs::WebGPUArray...)
    launch(KernelAdaptor(out.device), f, out, (x, xs...))
    out
end
