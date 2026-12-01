# Browser executor: the WebGPU calls are made by js/webgpu.mjs. In a program compiled to WebAssembly
# by WasmCodegen with `Config(import_libraries = ["webgpu"])`, `ccall((:name, "webgpu"), ...)` is a
# call of the import `webgpu.name`. Bytes go to JavaScript as arguments, and come back as the
# results of `pull`, 8 bytes a call.

"""
    JSExecutor(; heap_size)

The browser's WebGPU, for a Julia program compiled to WebAssembly by WasmCodegen with
`Config(import_libraries = ["webgpu"])`, which js/webgpu.mjs provides the imports of. The
executor has a device of its own, of a hardware adapter (software ones are rejected), with the
WebGPU default limits, and the zero-initialised heap buffer of `heap_size` bytes. Must be
released with `close`.

Its constructor, `create_pipeline` and `heap_read` wait for the GPU (through JSPI), and are where
the errors of WebGPU calls surface, as a `WebGPUError`: those of `heap_write` and `dispatch` at
the next of them.
"""
mutable struct JSExecutor
    id::Int32            # of the executor in js/webgpu.mjs; 0 once closed
    const heap_size::Int

    function JSExecutor(; heap_size::Integer)
        check_heap_size(heap_size)
        ex = new(ccall((:create, "webgpu"), Int32, ()), heap_size)
        try
            check(ex)
            check_heap_limit(heap_size, ccall((:max_heap_size, "webgpu"), Int64, (Int32,), ex.id))
            ccall((:init_heap, "webgpu"), Cvoid, (Int32, Int64, Int64), ex.id, heap_size, ARGS_CAPACITY)
            check(ex)
        catch
            close(ex)
            rethrow()
        end
        ex
    end
end

struct JSPipeline
    owner::JSExecutor
    id::Int32
end
pipeline_type(::Type{JSExecutor}) = JSPipeline

"""The `n` bytes that the last `heap_read` or `error_message` of the executor `id` left for Julia."""
function pull_bytes(id::Int32, n::Integer)
    out = Vector{UInt8}(undef, n)
    for k in 0:cld(n, 8)-1
        w = ccall((:pull, "webgpu"), UInt64, (Int32, Int64), id, k)
        for j in 1:min(8, n - 8k)
            out[8k+j] = (w >> (8 * (j - 1))) % UInt8
        end
    end
    out
end

# the errors JavaScript has seen since the last check, and a lost device, which stays lost
function check(ex::JSExecutor)
    n = ccall((:error_message, "webgpu"), Int64, (Int32,), ex.id)
    n == 0 || throw(WebGPUError(String(pull_bytes(ex.id, n))))
end

Base.isopen(ex::JSExecutor) = ex.id != 0

"""Release the executor's device and buffers. Idempotent."""
function Base.close(ex::JSExecutor)
    isopen(ex) && ccall((:close, "webgpu"), Cvoid, (Int32,), ex.id)
    ex.id = 0
    nothing
end

"""Compile `wgsl` (entry point `main`) into a compute pipeline using the executor's bind group layout."""
function create_pipeline(ex::JSExecutor, wgsl::String)
    check_open(ex)
    pipeline = ccall((:create_pipeline, "webgpu"), Int32, (Int32, String), ex.id, wgsl)
    check(ex)
    JSPipeline(ex, pipeline)
end

"""Write `bytes` into the heap at byte `offset`, ordered before all later dispatches and reads."""
function heap_write(ex::JSExecutor, offset::Integer, bytes::Vector{UInt8})
    check_open(ex)
    check_range(ex, offset, length(bytes))
    ccall((:heap_write, "webgpu"), Cvoid, (Int32, Int64, Vector{UInt8}), ex.id, offset, bytes)
end

"""
    dispatch(ex, pipeline, args, groups)

Run `pipeline` over `groups` workgroups with the argument block `args` bound at binding 0,
written to the argument buffer as a queue operation (see the `NativeExecutor` method).
"""
function dispatch(ex::JSExecutor, pipeline::JSPipeline, args::Vector{UInt8}, groups::NTuple{3,Integer})
    check_dispatch(ex, pipeline, args)
    x, y, z = map(UInt32, groups)
    ccall((:dispatch, "webgpu"), Cvoid, (Int32, Int32, Vector{UInt8}, UInt32, UInt32, UInt32),
          ex.id, pipeline.id, args, x, y, z)
end

"""
    heap_read(ex, offset, len) -> Vector{UInt8}

Blocking: waits for all submitted work, then returns heap bytes `offset .+ (0:len-1)`.
"""
function heap_read(ex::JSExecutor, offset::Integer, len::Integer)
    check_open(ex)
    check_range(ex, offset, len)
    ccall((:heap_read, "webgpu"), Cvoid, (Int32, Int64, Int64), ex.id, offset, len)
    check(ex)
    pull_bytes(ex.id, len)
end
