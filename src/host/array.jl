"""
    WebGPUArray(dev::Device, x::AbstractArray)
    WebGPUArray{T}(undef, dev::Device, dims)

An array in the heap of `dev`: a copy of `x`, or uninitialised. The element type is isbits
with primitive fields of 4 or 8 bytes (see [`WebGPUDeviceArray`](@ref)).

`map` and `map!` run on the device; `Array(x)` reads the array back, and is where exceptions
thrown in kernels surface (as a [`KernelError`](@ref)). Elements cannot be read or written
one by one. Release the memory with [`WebGPU.free`](@ref).
"""
mutable struct WebGPUArray{T,N,D<:Device} <: AbstractArray{T,N}
    const device::D
    offset::Int          # in the heap; 0 once freed, as word 0 is never allocated
    const dims::Dims{N}

    function WebGPUArray{T,N}(::UndefInitializer, device::D, dims::Dims{N}) where {T,N,D<:Device}
        check_heap_eltype(T)
        all(>=(0), dims) || throw(ArgumentError("negative dimensions $dims"))
        new{T,N,D}(device, alloc!(device, nbytes(T, dims)), dims)
    end
end
WebGPUArray{T}(::UndefInitializer, device::Device, dims::Dims{N}) where {T,N} = WebGPUArray{T,N}(undef, device, dims)

# every array has bytes of its own, so that it has an offset of its own
nbytes(::Type{T}, dims::Dims) where {T} = max(sizeof(T) * prod(dims), 4)
nbytes(x::WebGPUArray{T}) where {T} = nbytes(T, x.dims)

function WebGPUArray(device::Device, x::AbstractArray{T,N}) where {T,N}
    a = WebGPUArray{T,N}(undef, device, size(x))
    bytes = zeros(UInt8, nbytes(a))
    for (i, v) in enumerate(x)
        store_bytes!(bytes, (i - 1) * sizeof(T), v)
    end
    heap_write(device.executor, a.offset, bytes)
    a
end

function heap_offset(x::WebGPUArray)
    x.offset == 0 && throw(ArgumentError("the WebGPUArray has been freed"))
    x.offset
end

"""
    WebGPU.free(x::WebGPUArray)

Release the memory of `x`, which cannot be used afterwards.
"""
function free(x::WebGPUArray)
    release!(x.device, heap_offset(x), nbytes(x))
    x.offset = 0
    nothing
end

Base.size(x::WebGPUArray) = x.dims
Base.similar(x::WebGPUArray, ::Type{T}, dims::Dims) where {T} = WebGPUArray{T}(undef, x.device, dims)

Base.getindex(::WebGPUArray, ::Int...) =
    throw(ArgumentError("a WebGPUArray cannot be indexed element by element: use Array(x)"))
Base.setindex!(::WebGPUArray, _, ::Int...) =
    throw(ArgumentError("a WebGPUArray cannot be indexed element by element: use Array(x)"))

Base.show(io::IO, x::WebGPUArray{T,N}) where {T,N} =
    print(io, Base.dims2string(x.dims), " WebGPUArray{", T, ", ", N, "}", x.offset == 0 ? " (freed)" : "")
Base.show(io::IO, ::MIME"text/plain", x::WebGPUArray) = show(io, x)

"""An exception was thrown in a kernel on the device."""
struct KernelError <: Exception end
Base.showerror(io::IO, ::KernelError) =
    print(io, "KernelError: an exception was thrown on the device in a kernel run since the previous read")

"""Read the array back, after every kernel launched before; throw a `KernelError` if one of them threw."""
function Base.Array{T,N}(x::WebGPUArray{T,N}) where {T,N}
    ex = x.device.executor
    if !iszero(load_bytes(UInt32, heap_read(ex, 0, 4), 0))
        heap_write(ex, 0, zeros(UInt8, 4))
        throw(KernelError())
    end
    bytes = heap_read(ex, heap_offset(x), nbytes(x))
    out = Array{T,N}(undef, x.dims)
    for i in eachindex(out)
        out[i] = load_bytes(T, bytes, (i - 1) * sizeof(T))
    end
    out
end

# arrays move to the device, as on the other GPU back-ends, except isbits ones (lazy arrays, such
# as ranges), which kernels take as they are
Adapt.adapt_storage(device::Device, x::AbstractArray) = isbits(x) ? x : WebGPUArray(device, x)
Adapt.adapt_storage(::Device, x::WebGPUArray) = x
