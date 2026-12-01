"""
    WebGPUDeviceArray{T,N}(offset::UInt32, dims::NTuple{N,UInt32})

The device-side view of an array in the heap: element 1 at byte `offset`, then the elements in
column-major order, each in the host's layout of `T`. `T` is isbits with primitive fields of 4 or
8 bytes (Float32, Int32, UInt32, Int64, UInt64, and structs or tuples of them): Float64, Bool,
Int8, Int16 and unions are not supported.
"""
struct WebGPUDeviceArray{T,N} <: DenseArray{T,N}
    offset::UInt32
    dims::NTuple{N,UInt32}

    function WebGPUDeviceArray{T,N}(offset::UInt32, dims::NTuple{N,UInt32}) where {T,N}
        check_heap_eltype(T)
        offset % 4 == 0 || throw(ArgumentError("device array offset $offset is not a multiple of 4"))
        new{T,N}(offset, dims)
    end
end

Base.size(a::WebGPUDeviceArray) = map(Int, a.dims)
Base.IndexStyle(::Type{<:WebGPUDeviceArray}) = IndexLinear()

@inline address(a::WebGPUDeviceArray{T}, i::Int) where {T} = a.offset + ((i - 1) % UInt32) * UInt32(sizeof(T))

@inline function Base.getindex(a::WebGPUDeviceArray{T}, i::Int) where {T}
    @boundscheck checkbounds(a, i)
    heapload(T, address(a, i))
end

@inline function Base.setindex!(a::WebGPUDeviceArray{T}, v, i::Int) where {T}
    @boundscheck checkbounds(a, i)
    heapstore!(address(a, i), convert(T, v))
    return a
end

check_heap_eltype(T) = heap_eltype_ok(T) || throw(ArgumentError(
    "$T cannot be the element type of a device array: it must be isbits with primitive fields of " *
    "4 or 8 bytes (Float32, Int32, UInt32, Int64, UInt64, or structs and tuples of them); Float64, " *
    "Bool, Int8, Int16 and unions are not supported"))

"""
    check_argument_types(TT::Type{<:Tuple})

Throw an `ArgumentError` unless a kernel can take arguments of types `TT`: isbits, with
primitive fields of 1, 2, 4 or 8 bytes, and device arrays of heap element types only.
"""
function check_argument_types(@nospecialize(TT::Type{<:Tuple}))
    isbitstype(TT) || throw(ArgumentError("kernel arguments must be isbits, got $TT"))
    for (offset, P) in leaves(TT)
        sizeof(P) in (1, 2, 4, 8) || throw(ArgumentError(
            "the $(sizeof(P))-byte $P at byte $offset of the arguments $TT cannot be read by a kernel"))
    end
    check_device_arrays(TT)
end
check_device_arrays(@nospecialize(T::Type)) = foreach(k -> check_device_arrays(fieldtype(T, k)), 1:fieldcount(T))
check_device_arrays(::Type{<:WebGPUDeviceArray{T}}) where {T} = check_heap_eltype(T)
