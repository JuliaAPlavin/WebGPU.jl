"""Bytes at the start of the heap that are never allocated: word 0 is the error flag."""
const RESERVED_BYTES = 4

"""
    WebGPU.Device(E; heap_size)

A GPU through an executor of type `E` ([`NativeExecutor`](@ref), or [`JSExecutor`](@ref) in the
browser), with a heap of `heap_size` bytes that holds every [`WebGPUArray`](@ref) on it. Release
with `close`.

Kernels are compiled once per Julia session: after redefining a function that a kernel calls,
restart Julia.
"""
struct Device{E,P}
    executor::E
    free::Vector{UnitRange{Int}}   # free heap bytes: sorted, disjoint, never adjacent
    pipelines::Dict{UInt64,P}      # by `kernel_info(TT).key`
end
Device(::Type{E}; heap_size::Integer) where {E} =
    Device(E(; heap_size), [RESERVED_BYTES:heap_size-1], Dict{UInt64,pipeline_type(E)}())

function Base.close(dev::Device)
    close(dev.executor)
    empty!(dev.pipelines)
    nothing
end

Base.show(io::IO, dev::Device{E}) where {E} = print(io, "WebGPU.Device(", E, "; ", sum(length, dev.free; init = 0), " bytes free)")

struct OutOfMemory <: Exception
    bytes::Int
    largest_free::Int
end
Base.showerror(io::IO, e::OutOfMemory) = print(io, "OutOfMemory: cannot allocate ", e.bytes,
    " bytes on the device, its largest free block has ", e.largest_free, " bytes")

"""First fit: the heap offset of `nbytes` newly allocated bytes."""
function alloc!(dev::Device, nbytes::Int)
    i = findfirst(r -> length(r) >= nbytes, dev.free)
    isnothing(i) && throw(OutOfMemory(nbytes, maximum(length, dev.free; init = 0)))
    r = dev.free[i]
    length(r) == nbytes ? deleteat!(dev.free, i) : (dev.free[i] = first(r)+nbytes:last(r))
    first(r)
end

"""Return the `nbytes` bytes at heap offset `offset` to the free blocks, merging neighbours."""
function release!(dev::Device, offset::Int, nbytes::Int)
    free = dev.free
    r = offset:offset+nbytes-1
    i = searchsortedfirst(free, r; by = first)
    @assert (i == 1 || last(free[i-1]) < first(r)) && (i > length(free) || last(r) < first(free[i]))
    if i <= length(free) && first(free[i]) == last(r) + 1
        r = first(r):last(free[i])
        deleteat!(free, i)
    end
    if i > 1 && last(free[i-1]) + 1 == first(r)
        free[i-1] = first(free[i-1]):last(r)
    else
        insert!(free, i, r)
    end
    nothing
end
