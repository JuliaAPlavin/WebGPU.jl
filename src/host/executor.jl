# What every executor shares. An executor `ex` makes the WebGPU calls of a `Device`:
# `create_pipeline(ex, wgsl)`, `heap_write(ex, offset, bytes)`, `dispatch(ex, pipeline, args, groups)`,
# `heap_read(ex, offset, len)`, `close(ex)`, `isopen(ex)`, and `pipeline_type(E)`; it has a field
# `heap_size`. Its device has one heap buffer of `heap_size` bytes (binding 1, read-write storage)
# and one argument buffer of `ARGS_CAPACITY` bytes (binding 0, read-only storage), and its pipelines
# have entry point `main`.

# Fixed capacity of the argument buffer (binding 0); every argument block must fit.
const ARGS_CAPACITY = 16384

struct WebGPUError <: Exception
    msg::String
end
Base.showerror(io::IO, e::WebGPUError) = print(io, "WebGPUError: ", e.msg)

check_heap_size(heap_size::Integer) = heap_size > 0 && heap_size % 4 == 0 ||
    throw(ArgumentError("heap_size must be a positive multiple of 4, got $heap_size"))

check_heap_limit(heap_size::Integer, max_heap::Integer) = heap_size <= max_heap ||
    throw(ArgumentError("heap_size $heap_size exceeds the device limit of $max_heap bytes"))

check_open(ex) = isopen(ex) || throw(ArgumentError("the executor is closed"))

function check_range(ex, offset::Integer, len::Integer)
    offset % 4 == 0 && len % 4 == 0 ||
        throw(ArgumentError("heap offset $offset and length $len must be multiples of 4"))
    0 <= offset && 0 <= len && offset + len <= ex.heap_size ||
        throw(ArgumentError("heap range $offset:+$len is outside the heap of $(ex.heap_size) bytes"))
end

function check_dispatch(ex, pipeline, args::AbstractVector{UInt8})
    check_open(ex)
    pipeline.owner === ex || throw(ArgumentError("the pipeline was created by another executor"))
    length(args) % 4 == 0 && length(args) <= ARGS_CAPACITY ||
        throw(ArgumentError("argument block length $(length(args)) must be a multiple of 4 and at most $ARGS_CAPACITY"))
end
